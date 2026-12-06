#include "problem.h"

#include <algorithm>

namespace mhd
{

  template <int dim>
  void MHDProblem<dim>::refine_grid_simple()
  {
    // simple rule for mesh refinement
#ifdef USE_TIMER
    TimerOutput::Scope t(computing_timer, "refine-simple");
#endif
    meshLev=meshMinLev;
    Vector<float> estimated_error_per_cell(triangulation.n_active_cells());
    KellyErrorEstimator<dim>::estimate(dof_handler,
                                        QGauss<dim-1>(fe.degree+1),
                                        {},
                                        distributed_solution,
                                        estimated_error_per_cell);
     parallel::distributed::GridRefinement::
     refine_and_coarsen_fixed_fraction(triangulation,
                                    estimated_error_per_cell,
                                    0.8, 0.05);
    // bound maximum and minimum refinement levels
    typename Triangulation<dim>::active_cell_iterator cell;
    if(triangulation.n_levels() > meshMaxLev)
      for(cell = triangulation.begin_active(meshMaxLev);
          cell != triangulation.end(); ++cell)
        cell->clear_refine_flag();
    for(cell = triangulation.begin_active(meshMinLev);
        cell != triangulation.end_active(meshMinLev); ++cell)
      cell->clear_coarsen_flag();
      
    transfer_solution();
    
    //cell = triangulation.begin_active(triangulation.n_levels()-1);
    mhdeq->setMinh(GridTools::minimal_cell_diameter(triangulation)/FEO);
  }
  
  template <int dim>
  void MHDProblem<dim>::refine_grid_rule()
  {
    // refine cell according to the shock indicator
#ifdef USE_TIMER
    TimerOutput::Scope t(computing_timer, "refine-shocks");
#endif
    meshLev=meshMinLev;
    typename Triangulation<dim>::active_cell_iterator
            cell = triangulation.begin_active(),
            endc = triangulation.end();
    for (unsigned int cell_no=0; cell!=endc; ++cell,++cell_no)
      if(cell->is_locally_owned()){
        const unsigned int cLev=cell->level();
        meshLev=std::max(meshLev,cLev);
        cell->clear_coarsen_flag();
        cell->clear_refine_flag();
        if ((cLev < meshMaxLev) &&
            (shockIndicator(cell_no) > meshRefGrad))
          cell->set_refine_flag();
        else if ((cLev > meshMinLev) &&
                (shockIndicator(cell_no) < meshCoaGrad))
          cell->set_coarsen_flag();
      }
      
    transfer_solution();
    
    //cell = triangulation.begin_active(triangulation.n_levels()-1);
    mhdeq->setMinh(GridTools::minimal_cell_diameter(triangulation)/FEO);
    meshLev=Utilities::MPI::max(meshLev,mpi_communicator);
  }
  
  template <int dim>
  void MHDProblem<dim>::transfer_solution()
  {
    // trasfer solution from old mesh to the new one
#ifdef USE_TIMER
    TimerOutput::Scope t(computing_timer, "solution transfer");
#endif
    parallel::distributed::SolutionTransfer<dim, LA::MPI::Vector> 
        solution_transfer(dof_handler);
    
    triangulation.prepare_coarsening_and_refinement();
    solution_transfer.prepare_for_coarsening_and_refinement(solution);
    
    triangulation.execute_coarsening_and_refinement();  // Actual mesh refinement
    setup_system();  // resize vectors
    
    solution_transfer.interpolate(distributed_solution);
    project_magnetic_field_after_transfer(distributed_solution);
    
    solution=distributed_solution;
    //old_solution=solution;
  }
  
  template <int dim>
    void MHDProblem<dim>::setShockSmoothCoef()
    {
#ifdef USE_TIMER
      TimerOutput::Scope t(computing_timer, "set Shock Smooth Coef");
#endif

      QGaussLobatto<dim> quadrature(FEO+1);
      FEValues<dim> fe_values(fe, quadrature,
          update_values);

      const unsigned int n_q_points = fe_values.n_quadrature_points;

      std::vector<Vector<double>> values(n_q_points, Vector<double>(Nv));

      typename DoFHandler<dim>::active_cell_iterator cell = dof_handler.begin_active(),
               endc = dof_handler.end();

      unsigned int cellNo=0;
      for (; cell != endc; ++cell,++cellNo)
      {
        if (!cell->is_locally_owned()) continue; // only process locally owned cells (but keep idx for correct indexing)

        const double hK = cell->diameter();
        fe_values.reinit(cell);

        fe_values.get_function_values(solution, values);

        /*double norm_rho = 0.0;
        double norm_pi  = 0.0;
        double norm_B   = 0.0;
        double norm_J   = 0.0;*/
        double max_rho  = 0.0;
        double max_pi  = 0.0;
        double max_B   = 0.0;
        double max_J   = 0.0;
        double min_pi  = 1e99;
        double min_B   = 1e99;
        double min_J   = 1e99;
        double min_rho   = 1e99;

        for (unsigned int q = 0; q < n_q_points; ++q)
        {
          //const double Jxw = fe_values.JxW(q);

          const double rho_q = values[q][0];
          //norm_rho += rho_q * rho_q;// * Jxw;
          max_rho = std::max(max_rho,rho_q);
          min_rho = std::min(min_rho,rho_q);

          const double pi0 = values[q][1], pi1 = values[q][2], pi2 = values[q][3];
          double pow2=pi0*pi0 + pi1*pi1 + pi2*pi2;
          //norm_pi += (pow2);// * Jxw;
          max_pi = std::max(max_pi,pow2);
          min_pi = std::min(min_pi,pow2);

          const double B0 = values[q][4], B1 = values[q][5], B2 = values[q][6];
          pow2 = B0*B0 + B1*B1 + B2*B2;
          //norm_B += (pow2);// * Jxw;
          max_B = std::max(max_B,pow2);
          min_B = std::min(min_B,pow2);

          const double J0 = values[q][8], J1 = values[q][9], J2 = values[q][10];
          pow2 = J0*J0 + J1*J1 + J2*J2;
          //norm_J += (pow2);// * Jxw;
          max_J = std::max(max_J,pow2);
          min_J = std::min(min_J,pow2);
        } // q loop

        // avoid division by zero and compute sensors
        const double Srho = (max_rho - min_rho) * hK;
        const double Spi  = std::sqrt(max_pi-min_pi) * hK;
        const double SB   = std::sqrt(max_B-min_B) * hK;
        const double SJ   = std::sqrt(max_J-0*min_J) * hK;

        const double Smax = std::max({Srho, Spi, SB, SJ});
        shockIndicator[cellNo] = std::log(1.0 + Smax);
      } // cell loop
    }

  template <int dim>
  void
  MHDProblem<dim>::project_magnetic_field_after_transfer(LA::MPI::Vector &Bstar)
  {
  #ifdef USE_TIMER
      TimerOutput::Scope t(computing_timer,
                           "magnetic field projection");
  #endif
  
      constexpr unsigned int B0 = 4; // Bx, By, Bz
  
      const unsigned int dofs_per_cell = fe.dofs_per_cell;
      const unsigned int n_q =
          QGauss<dim>(fe.degree + 1).size();
  
      QGauss<dim> quadrature(fe.degree + 1);
      UpdateFlags flags = update_values | update_gradients | update_JxW_values;
      FEValues<dim> fe_values(fe, quadrature, flags);
  
      // Build constraints
      IndexSet locally_relevant_dofs;
      DoFTools::extract_locally_relevant_dofs( dof_handler, locally_relevant_dofs);
      LA::MPI::Vector Bstar_with_ghosts;
      Bstar_with_ghosts.reinit(dof_handler.locally_owned_dofs(),
                               locally_relevant_dofs,
                               mpi_communicator);
      Bstar_with_ghosts = Bstar;
      Bstar_with_ghosts.update_ghost_values();

      constraints.clear();
      constraints.reinit( dof_handler.locally_owned_dofs(), locally_relevant_dofs);
      // Hanging-node constraints from AMR.
      DoFTools::make_hanging_node_constraints(dof_handler, constraints);
      constraints.close();
      
      // Build distributed sparsity pattern
      DynamicSparsityPattern dsp( locally_relevant_dofs);
      DoFTools::make_sparsity_pattern( dof_handler, dsp, constraints,  /*keep_constrained_dofs =*/ false);
      SparsityTools::distribute_sparsity_pattern(dsp, dof_handler.locally_owned_dofs(), mpi_communicator, locally_relevant_dofs);
      
      // Initialize projection matrix
      projection_matrix.reinit(
          dof_handler.locally_owned_dofs(),
          dof_handler.locally_owned_dofs(),
          dsp,
          mpi_communicator);

      LA::MPI::Vector rhs;
      LA::MPI::Vector delta_B;
      rhs.reinit(dof_handler.locally_owned_dofs(), mpi_communicator);
      delta_B.reinit(dof_handler.locally_owned_dofs(), mpi_communicator);
  
      // Local objects
      FullMatrix<double>                   cell_matrix(dofs_per_cell, dofs_per_cell);
      Vector<double>                       cell_rhs(dofs_per_cell);
      std::vector<types::global_dof_index> local_dof_indices(dofs_per_cell);
      std::vector<std::vector<Tensor<1,dim>>>  gradients(n_q, std::vector<Tensor<1,dim>>(fe.n_components()));
      std::vector<unsigned int> components(dofs_per_cell);
      std::vector<unsigned int> magnetic_dofs;
      for (unsigned int i = 0; i < dofs_per_cell; ++i)
      {
          components[i] = fe.system_to_component_index(i).first;
          if (components[i] >= B0 && components[i] < B0 + dim)
              magnetic_dofs.push_back(i);
      }
      std::vector<double> divB(n_q);
      std::vector<double> div_phi(dofs_per_cell);
      std::vector<double> shape_values(dofs_per_cell);
  
      // Assembly
      for (const auto &cell : dof_handler.active_cell_iterators())
      {
          if (!cell->is_locally_owned()) continue;
  
          fe_values.reinit(cell);
          // Projection parameters
          // Controls removal of interpolation-generated div(B).
          // Small value is intentional:
          // we do NOT want this operation to diffuse the current sheet.
          const double h = cell->diameter();
          const double lambda_div = 0.01 * h * h;

          cell_matrix = 0.0;
          cell_rhs    = 0.0;
  
          // Gradients of all components
          fe_values.get_function_gradients(Bstar_with_ghosts, gradients);
 
          for (unsigned int i = 0; i < dofs_per_cell; ++i) {
              const unsigned int ci = components[i];
              if (ci < B0 || ci >= B0 + dim) cell_matrix(i,i) = 1.0;
          }

          // Local div(B*)
          std::fill(divB.begin(), divB.end(), 0.0);
          for (unsigned int q = 0; q < n_q; ++q)
              for (unsigned int d = 0; d < dim; ++d)
                  divB[q] += gradients[q][B0 + d][d];
  
          // Local projection
          // Only magnetic components 4..6 participate.
          for (unsigned int q = 0; q < n_q; ++q){
              const double JxW = fe_values.JxW(q);

              for (unsigned int i : magnetic_dofs)
              {
                  const unsigned int di = components[i] - B0;
                  const Tensor<1,dim> grad_i = fe_values.shape_grad(i,q);
                  div_phi[i] = grad_i[di];
                  shape_values[i] = fe_values.shape_value(i,q);
              }

              for (unsigned int i : magnetic_dofs)
              {
                  const double div_phi_i = div_phi[i];
                  const double phi_i = shape_values[i];

                  for (unsigned int j : magnetic_dofs)
                  {
                      const double div_phi_j = div_phi[j];
                      const double phi_j = shape_values[j];
                      const double mass_term =
                          components[i] == components[j] ? phi_i * phi_j : 0.0;
                      cell_matrix(i,j) +=
                          (mass_term
                           + lambda_div * div_phi_i * div_phi_j)
                          * JxW;
                  }
          
                  cell_rhs(i) += -lambda_div * divB[q] * div_phi_i * JxW;
              }
          }
          cell->get_dof_indices(local_dof_indices);

          constraints.distribute_local_to_global(
              cell_matrix,
              cell_rhs,
              local_dof_indices,
              projection_matrix,
              rhs);
      }
  
      projection_matrix.compress(VectorOperation::add);
      rhs.compress(VectorOperation::add);
  
      // Solve projection system
      const double rhs_norm = rhs.l2_norm();
      if (rhs_norm < 1e-14) return;

      SolverControl solver_control(CGMmaxIt,
                                   std::max(1e-14, 1e-8 * rhs_norm));
      LA::SolverCG solver( solver_control);
      LA::MPI::PreconditionJacobi preconditioner;
      preconditioner.initialize(projection_matrix);
      solver.solve(projection_matrix, delta_B, rhs, preconditioner);

      // Apply correction
      // delta_B contains only magnetic DoFs.
      Bstar += delta_B;
      Bstar.compress(VectorOperation::add);
  }
} // end of namespace mhd
