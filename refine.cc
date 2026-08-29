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
          update_values | update_gradients | update_quadrature_points /*| update_JxW_values*/);

      const unsigned int n_q_points = fe_values.n_quadrature_points;

      std::vector<Vector<double>> values(n_q_points, Vector<double>(Nv));
      std::vector<std::vector<Tensor<1,dim>>> gradients(n_q_points,
          std::vector<Tensor<1,dim>>(Nv));

      typename DoFHandler<dim>::active_cell_iterator cell = dof_handler.begin_active(),
               endc = dof_handler.end();

      unsigned int cellNo=0;
      for (; cell != endc; ++cell,++cellNo)
      {
        if (!cell->is_locally_owned()) continue; // only process locally owned cells (but keep idx for correct indexing)

        const double hK = cell->diameter();
        fe_values.reinit(cell);

        fe_values.get_function_values(solution, values);
        fe_values.get_function_gradients(solution, gradients);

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
        const double SJ   = std::sqrt(max_J-min_J) * hK;

        const double Smax = std::max({Srho, Spi, SB, 4*SJ});
        shockIndicator[cellNo] = std::log(1.0 + Smax);
      } // cell loop
    }

} // end of namespace mhd
