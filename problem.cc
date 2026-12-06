#include <iostream>
#include <cstdio>
#include <algorithm>
#include <cmath>

#include "problem.h"

namespace mhd
{
  template <int dim> // One dimension - all MHD variables are aproximated by Lagrange elements
  MHDProblem<dim>::MHDProblem(Params &pars) : mpi_communicator(MPI_COMM_WORLD),
                                              triangulation(mpi_communicator,
                                                            typename Triangulation<dim>::MeshSmoothing(Triangulation<dim>::smoothing_on_refinement |
                                                                                                       Triangulation<dim>::smoothing_on_coarsening)),
                                              dof_handler(triangulation),                              // dof_handler_s(triangulation),
                                              FEO(pars.getMinElementDegree()), fe(FE_Q<dim>(FEO), Nv), // fes(FEO),
                                              pcout(std::cout,
                                                    (Utilities::MPI::this_mpi_process(mpi_communicator) == 0))
#ifdef USE_TIMER
                                              ,
                                              computing_timer(mpi_communicator, pcout,
                                                              TimerOutput::summary,
                                                              TimerOutput::wall_times)
#endif
  {
    setup_parameters(pars);
  }
  /*
  template <> // velocity is Arnold-Boffi-Falk (2D vectors) elements, B is Nedelec (2D vectors) elm. and the rest is Lagrange
  MHDProblem<2>::MHDProblem(Params &pars) :
      mpi_communicator(MPI_COMM_WORLD),
      triangulation(mpi_communicator,
                    typename Triangulation<2>::MeshSmoothing
                    (Triangulation<2>::smoothing_on_refinement |
                    Triangulation<2>::smoothing_on_coarsening)),
      dof_handler(triangulation), //dof_handler_s(triangulation),
      FEO(pars.getMinElementDegree()),
      fe(FE_DGQ<2>(FEO), 1, FE_Q<2>(FEO), 7,FE_Q<2>(FEO), 4),
      //fe(FE_Q<2>(FEO), 1, FE_RaviartThomas<2>(FEO), 1, FE_Q<2>(FEO), 1, FE_Nedelec<2>(FEO), 1, FE_Q<2>(FEO), 6),
      //fes(FEO),
      pcout(std::cout,
          (Utilities::MPI::this_mpi_process(mpi_communicator) == 0))
#ifdef USE_TIMER
      ,computing_timer(mpi_communicator, pcout,
                    TimerOutput::summary,
                    TimerOutput::wall_times)
#endif
  {
    setup_parameters(pars);
  }
  */
  //   template <>  // velocity is Arnold-Boffi-Falk (3D vectors) elements, B is Nedelec (3D vectors) elm. and the rest is Lagrange
  //   MHDProblem<3>::MHDProblem(Params &pars) :
  //       mpi_communicator(MPI_COMM_WORLD),
  //       triangulation(mpi_communicator,
  //                     typename Triangulation<3>::MeshSmoothing
  //                     (Triangulation<3>::smoothing_on_refinement |
  //                     Triangulation<3>::smoothing_on_coarsening)),
  //       dof_handler(triangulation), //dof_handler_s(triangulation),
  //       FEO(pars.getMinElementDegree()),
  //       fe(FE_Q<3>(FEO), 1, FE_RaviartThomas<3>(FEO), 1, FE_Nedelec<3>(FEO), 1, FE_Q<3>(FEO), 5),
  //       //fes(FEO),
  //       pcout(std::cout,
  //           (Utilities::MPI::this_mpi_process(mpi_communicator) == 0))
  // #ifdef USE_TIMER
  //       ,computing_timer(mpi_communicator, pcout,
  //                     TimerOutput::summary,
  //                     TimerOutput::wall_times)
  // #endif
  //   {
  //     setup_parameters(pars);
  //   }

  template <int dim>
  MHDProblem<dim>::~MHDProblem()
  {
    dof_handler.clear();
    // dof_handler_s.clear();
    delete initial_values;
    delete[] DIRK;
    delete mhdeq;
  }

  template <int dim>
  void MHDProblem<dim>::setup_parameters(Params &pars)
  {
    int initCond;

    pcout << "Element degree: " << fe.degree << std::endl;

    pcout << "Parsing parameters" << std::endl;
    pars.prm.enter_subsection("Output");
    {
      outputFreq = pars.prm.get_double("Output frequency");
      std::string fmt = pars.prm.get("Output format");
      if (fmt == "h5")
        outputFmt = 1;
      else
        outputFmt = 0;
    }
    pars.prm.leave_subsection();
    pars.prm.enter_subsection("Simulation");
    {
      totalTime = pars.prm.get_double("Total time");
      initCond = pars.prm.get_integer("Initial condition");
    }
    pars.prm.leave_subsection();
    pars.prm.enter_subsection("Numerics");
    {
      CGMmaxIt = pars.prm.get_integer("CGM interations");
      CGMprec = pars.prm.get_double("CGM tolerance");
      linmaxIt = pars.prm.get_integer("Number of linearizations");
      linPrec = pars.prm.get_double("Linearization tolerance");
      linLevel = pars.prm.get_integer("Simple level");
      gausIntOrd = pars.prm.get_integer("Gauss int ord");
      intMethod = pars.prm.get_integer("Time integration");
    }
    pars.prm.leave_subsection();
    pars.prm.enter_subsection("Mesh refinement");
    {
      meshMinLev = pars.prm.get_integer("Minimum level");
      meshMaxLev = pars.prm.get_integer("Maximum level");
      meshRefGrad = pars.prm.get_double("Refining gradient"); // switch sign for human convenience
      meshCoaGrad = pars.prm.get_double("Coarsing gradient");
      initSplit = pars.prm.get_integer("Initial division");
      initRefin = pars.prm.get_integer("Initial refinement");
    }
    pars.prm.leave_subsection();
    pars.prm.enter_subsection("Simulation");
    {
      initCond = pars.prm.get_integer("Initial condition");

      pars.prm.enter_subsection("Box");
      {
        boxP1[0] = pars.prm.get_double("x_min");
        boxP1[1] = pars.prm.get_double("y_min");
        if (dim == 3)
          boxP1[2] = pars.prm.get_double("z_min");
        boxP2[0] = pars.prm.get_double("x_max");
        boxP2[1] = pars.prm.get_double("y_max");
        if (dim == 3)
          boxP2[2] = pars.prm.get_double("z_max");
      }
      pars.prm.leave_subsection();
    }
    pars.prm.leave_subsection();

    pars.setBC(&BCmap[0]); // sets kind of BC for six box sides

    switch (initCond)
    {
    case 0:
      initial_values = new mhdBlast<dim>(pars);
      break;
    case 1:
      initial_values = new harris<dim>(pars);
      break;
    case 2:
      initial_values = new TitovDemoulin<dim>(pars);
      break;
    case 3:
      initial_values = new debug<dim>(pars);
      break;
    }

    mhdeq = new MHDequations<dim>(pars, mpi_communicator);
    mhdeq->setBoxRef(&boxP1, &boxP2);

    switch (intMethod)
    {
    case 1:
    case 2:
    case 3:
    case 4:
    case 5:
      timeStepInt = &MHDProblem::DIRKmethod;
      mhdeq->setDIRKMethod(intMethod - 1);
      break;
    default:
      timeStepInt = &MHDProblem::thetaMethod;
      mhdeq->setThetaMethod();
      break;
    }

    DIRK = new LA::MPI::Vector[mhdeq->DIRK.maxStageAll];
  }
  /*
   template <int dim>
   void MHDProblem<dim>::setDofMapping()
   {
     // Set mapping from dof to MHD system component and vice versa
     QGauss<dim> quadrature(FEO+gausIntOrd);
     double intFEval;
     FEValues<dim> fe_values(fe, quadrature, update_values | update_quadrature_points);
     fe_values.reinit(dof_handler.begin_active());
     for(unsigned int i=0;i<fe_values.dofs_per_cell;i++)
       for(unsigned int k=0;k<Nv;k++){
         intFEval=0.0;
         for(unsigned int l=0;l<fe_values.n_quadrature_points;l++)     // sum it for all q_points
           intFEval+=std::fabs(fe_values.shape_value_component(i,l,k));
         if (intFEval>1e-6){
           stv2dof.cmpInx.push_back(k);
           stv2dof.dof.push_back(i);
         }
       }
     stv2dof.Ndofs=stv2dof.cmpInx.size();

     //std::vector<std::array<int, Nv>> stateD;
     std::vector<unsigned int> indx(stv2dof.cmpInx);
     std::vector<unsigned int> dof(stv2dof.dof);
     unsigned int i=0; // index of the state vector
     for(;;){  // create state vector mapping
       if (indx.size()==0) break;
       stv2dof.stateD.push_back(std::array<unsigned int, Nv>());
       for(unsigned int k=0;k<Nv;k++){ // we need to find all variables to construct one state vector
         unsigned int l,ins=indx.size();
         for(l=0;l<ins;l++)
           if (indx[l]==k){
             stv2dof.stateD[i][k]=dof[l];
             indx.erase(indx.begin()+l);
             dof.erase(dof.begin()+l);
             break;
           }
         if (l==ins) stv2dof.stateD[i][k]=-1; // nothing is found - no more corresponding basis fce.
       }
       i++;
     }
     stv2dof.Nstv=stv2dof.stateD.size();

     mhdeq->reinitFEval(); // TODO: set this somewhere!

     operator_matrixes = new FullMatrix<double>[stv2dof.Nstv];
     for(unsigned int i=0;i<stv2dof.Nstv;i++)
         operator_matrixes[i].reinit(Ne,Nv);
   }
   */

  template <int dim>
  void MHDProblem<dim>::setup_system()
  {
#ifdef USE_TIMER
    TimerOutput::Scope t(computing_timer, "setup");
#endif

    dof_handler.distribute_dofs(fe);
    locally_owned_dofs = dof_handler.locally_owned_dofs();
    DoFTools::extract_locally_relevant_dofs(dof_handler,
                                            locally_relevant_dofs);

    constraints.clear();
    constraints.reinit(dof_handler.locally_owned_dofs(), locally_relevant_dofs);
    DoFTools::make_hanging_node_constraints(dof_handler, constraints);
    constraints.close();

    // CompressedSimpleSparsityPattern csp(locally_relevant_dofs);
    DynamicSparsityPattern sparsity_pattern(locally_relevant_dofs);
    DoFTools::make_sparsity_pattern(dof_handler, sparsity_pattern,
                                    constraints, false);
    SparsityTools::distribute_sparsity_pattern(sparsity_pattern,
                                               dof_handler.locally_owned_dofs(),
                                               mpi_communicator,
                                               locally_relevant_dofs);
    system_matrix.reinit(locally_owned_dofs,
                         locally_owned_dofs,
                         sparsity_pattern,
                         mpi_communicator);

    solution.reinit(locally_owned_dofs, locally_relevant_dofs, mpi_communicator);
    lin_solution.reinit(locally_owned_dofs, locally_relevant_dofs, mpi_communicator);
    old_solution.reinit(locally_owned_dofs, locally_relevant_dofs, mpi_communicator);
    if (intMethod > 0)
      for (unsigned int i = 0; i < mhdeq->DIRK.maxStageAll; i++)
        DIRK[i].reinit(locally_owned_dofs, locally_relevant_dofs, mpi_communicator);
    system_rhs.reinit(locally_owned_dofs, mpi_communicator); // no ghosts
    residue.reinit(locally_owned_dofs, locally_relevant_dofs, mpi_communicator);
    distributed_solution.reinit(locally_owned_dofs, mpi_communicator); // for solver - no ghosts
    shockIndicator.reinit(triangulation.n_active_cells());
    shockWeights.reinit(triangulation.n_active_cells() * Nv);

    shockIndicator = 1.0;
    shockWeights = 1.0;
    // make a array for eta
    // dof_handler_s.distribute_dofs(fes);
    // local_dofs = dof_handler_s.locally_owned_dofs();
    // DoFTools::extract_locally_relevant_dofs(dof_handler_s,
    //                                     local_relevant_dofs);
    //     eta.reinit(local_dofs, local_relevant_dofs, mpi_communicator);
    //     eta_dist.reinit(local_dofs, mpi_communicator);  // for solver - no ghosts
  }

  template <int dim>
  void MHDProblem<dim>::assemble_system(const bool allow_local_freezing,
                                        const bool count_cell_statistics)
  {
#ifdef USE_TIMER
    TimerOutput::Scope t(computing_timer, "assembly");
#endif
    mhdeq->resetDtEstimate();
    double *weights = mhdeq->getWeights();
    QGauss<dim> quadrature_formula(FEO + gausIntOrd);
    QGauss<dim - 1> face_quadrature_formula(FEO + gausIntOrd);

    //     FEValues<dim> fes_values(fes, quadrature_formula,
    //                              update_values   | update_gradients);
    //     FEFaceValues<dim> fes_face_values(fes, face_quadrature_formula,
    //                              update_values   | update_gradients);

    FEValues<dim> fe_values(fe, quadrature_formula,
                            update_values | update_gradients |
                                update_quadrature_points | update_JxW_values);

    FEFaceValues<dim> fe_face_values(fe, face_quadrature_formula,
                                     update_values | update_gradients |
                                         update_normal_vectors | update_JxW_values);

    const unsigned int dofs_per_cell = fe.dofs_per_cell;
    const unsigned int n_q_points = quadrature_formula.size();
    const unsigned int n_f_q_points = face_quadrature_formula.size();

    Vector<double> cell_rhs_lin(Ne);
    FullMatrix<double> cell_matrix(dofs_per_cell, dofs_per_cell);
    Vector<double> cell_rhs(dofs_per_cell);

    mhdeq->reinitFEval(dofs_per_cell);
    if (operator_matrixes.size() != dofs_per_cell)
    {
      operator_matrixes.resize(dofs_per_cell);
      for (FullMatrix<double> &matrix : operator_matrixes)
        matrix.reinit(Ne, Nv);
    }

    for (unsigned int stage = 0; stage < 5; ++stage)
    {
      auto &values = qp_state_values[stage];
      values.resize(n_q_points);
      for (Vector<double> &value : values)
        if (value.size() != Nv)
          value.reinit(Nv);

      auto &gradients = qp_state_gradients[stage];
      gradients.resize(n_q_points);
      for (std::vector<Tensor<1, dim>> &gradient : gradients)
        if (gradient.size() != Nv)
          gradient.resize(Nv);
    }

    std::vector<Vector<double>> &old_sv = qp_state_values[0];
    std::vector<Vector<double>> &lin_sv = qp_state_values[1];
    std::vector<Vector<double>> &dirk1v = qp_state_values[2];
    std::vector<Vector<double>> &dirk2v = qp_state_values[3];
    std::vector<Vector<double>> &dirk3v = qp_state_values[4];

    std::vector<std::vector<Tensor<1, dim>>> &old_sg = qp_state_gradients[0];
    std::vector<std::vector<Tensor<1, dim>>> &lin_sg = qp_state_gradients[1];
    std::vector<std::vector<Tensor<1, dim>>> &dirk1g = qp_state_gradients[2];
    std::vector<std::vector<Tensor<1, dim>>> &dirk2g = qp_state_gradients[3];
    std::vector<std::vector<Tensor<1, dim>>> &dirk3g = qp_state_gradients[4];
    std::vector<Vector<double>> *pVecVec[5];
    std::vector<std::vector<Tensor<1, dim>>> *pVecTen[5];

    pVecVec[0] = &old_sv;
    pVecVec[1] = &lin_sv;
    pVecVec[2] = &dirk1v;
    pVecVec[3] = &dirk2v;
    pVecVec[4] = &dirk3v;

    pVecTen[0] = &old_sg;
    pVecTen[1] = &lin_sg;
    pVecTen[2] = &dirk1g;
    pVecTen[3] = &dirk2g;
    pVecTen[4] = &dirk3g;

    std::vector<types::global_dof_index> local_dof_indices(dofs_per_cell);

    std::vector<Vector<double>> rhs_values(n_q_points, Vector<double>(Ne));
    std::vector<Vector<double>> face_state_values(n_f_q_points,
                                                   Vector<double>(Nv));
    std::vector<double> dn(dofs_per_cell);
    std::vector<unsigned int> comp(dofs_per_cell);
    for (unsigned int i = 0; i < dofs_per_cell; ++i)
      comp[i] = fe.system_to_component_index(i).first;

    system_matrix = 0.0;
    system_rhs = 0.0;

    // Now we can begin with the loop over all cells:
    typename DoFHandler<dim>::active_cell_iterator cell = dof_handler.begin_active(),
                                                   endc = dof_handler.end(); //,
                                                                             //                                                    cells = dof_handler_s.begin_active();
    unsigned int cellNo = 0;
    for (; cell != endc; ++cell, ++cellNo)
      if (cell->is_locally_owned())
      {
        if (count_cell_statistics)
          ++total_cell_assemblies;

        cell_matrix = 0;
        cell_rhs = 0;

        fe_values.reinit(cell);
        //         fes_values.reinit(cells);

        cell->get_dof_indices(local_dof_indices);

        double w_e = std::pow(
            2.0, 0.02 * (static_cast<double>(cell->level()) - 6));
        w_e = std::clamp(w_e, 0.9, 1.1);

        bool freeze_linearization = false;
        if (allow_local_freezing)
        {
          double max_update = 0.0;
          for (const types::global_dof_index dof : local_dof_indices)
            max_update =
                std::max(max_update,
                         std::abs(lin_solution[dof] - solution[dof]));
          freeze_linearization = max_update < 0.1 * linPrec;
        }

        if (freeze_linearization)
        {
          if (count_cell_statistics)
            ++skipped_cell_assemblies;

          fe_values.get_function_values(lin_solution, lin_sv);

          for (unsigned int q_point = 0; q_point < n_q_points; ++q_point)
          {
            const double weighted_JxW = fe_values.JxW(q_point) * w_e;
            for (unsigned int i = 0; i < dofs_per_cell; ++i)
            {
              const unsigned int ci = comp[i];
              const double phi_i = fe_values.shape_value(i, q_point);
              const double weighted_component_JxW =
                  weights[ci] * weighted_JxW;
              cell_rhs(i) += lin_sv[q_point][ci] * phi_i *
                             weighted_component_JxW;

              for (unsigned int j = 0; j < dofs_per_cell; ++j)
                if (comp[j] == ci)
                  cell_matrix(i, j) +=
                      phi_i * fe_values.shape_value(j, q_point) *
                      weighted_component_JxW;
            }
          }

          constraints.distribute_local_to_global(cell_matrix,
                                                 cell_rhs,
                                                 local_dof_indices,
                                                 system_matrix,
                                                 system_rhs);
          continue;
        }

        fe_values.get_function_values(old_solution, old_sv);
        fe_values.get_function_gradients(old_solution, old_sg);
        fe_values.get_function_values(lin_solution, lin_sv);
        fe_values.get_function_gradients(lin_solution, lin_sg);
        for (int i = 0; i <= mhdeq->DIRK.stage; i++)
        {
          fe_values.get_function_values(DIRK[i], *(pVecVec[2 + i]));
          fe_values.get_function_gradients(DIRK[i], *(pVecTen[2 + i]));
        }
        //         fe_values.get_function_values(residue, cell_residue);
        //         fes_values.get_function_values(eta, eta_v);
        //         fes_values.get_function_gradients(eta, eta_g);

        mhdeq->rhs.vector_value_list(fe_values.get_quadrature_points(),
                                     rhs_values);

        // determine error on the cell for choosing way of constructing matrix
        /*double maxErr=0.0;
        for(unsigned int q_point=0; q_point<n_q_points; ++q_point)
          for(unsigned int i=0; i<Nv; i++){
            double er=std::fabs(cell_residue[q_point](i));
            if (er>maxErr) maxErr=er;
          }

        if (maxErr<linPrec*1e-1){  // directly copy old linearization value into new linearization
          for(unsigned int point=0; point<n_q_points; ++point){

            for(unsigned int i=0; i<dofs_per_cell; ++i){
              const unsigned int cmp_i = fe.system_to_component_index(i).first;
              cell_rhs(i) += lin_sv[point][cmp_i]*
                                fe_values.shape_value(i,point)*
                                fe_values.JxW(point);

              cell_matrix(i,i) += fe_values.shape_value(i,point)*
                                fe_values.shape_value(i,point)*
                                fe_values.JxW(point);
            }
          }
        }else{*/
        // regular matrix construction
        mhdeq->useNRLinearization(cell->level() > linLevel /* || maxErr>linPrec*1e3*/); // No N-R lin.

        // Then assemble the entries of the local stiffness matrix and right
        // hand side vector.
        // final weight: favor stronger weighting for smaller elements, but clamp
        for (unsigned int q_point = 0; q_point < n_q_points; ++q_point)
        {
          mhdeq->set_state_vector_for_qp(pVecVec, pVecTen, q_point);
          //mhdeq->dumpenOsc(unsigned(cell->level()) == meshMaxLev, shockIndicator(cellNo) > meshRefGrad);
          mhdeq->setFEvals(fe_values, q_point);
          mhdeq->calucate_matrix_rhs(operator_matrixes, cell_rhs_lin);

          const double weighted_JxW = fe_values.JxW(q_point) * w_e;
          // Each FE_Q DoF has one active variable column.
          for (unsigned int i = 0; i < dofs_per_cell; i++)
          {
            const unsigned int ci = comp[i];
            for (unsigned int j = 0; j < dofs_per_cell; j++)
            {
              const unsigned int cj = comp[j];
              for (unsigned int m = 0; m < Ne; m++)
                cell_matrix(i, j) +=
                    operator_matrixes[i](m, ci) *
                    operator_matrixes[j](m, cj) *
                    weights[m] * weighted_JxW;
            }
            // Assembling the right hand side
            for (unsigned int l = 0; l < Ne; l++)
              cell_rhs(i) += operator_matrixes[i](l, ci) *
                             (rhs_values[q_point](l) + cell_rhs_lin(l)) *
                             weights[l] * weighted_JxW;

          } // end of i-loop
        } // end of q-points
        // Boundary conditions
        for (unsigned int face_number = 0; face_number < GeometryInfo<dim>::faces_per_cell; ++face_number)
        {
          if (!cell->face(face_number)->at_boundary())
            continue;

          fe_face_values.reinit(cell, face_number);

          const double h_face =
              std::max(cell->face(face_number)->measure(), 1e-12);

          const double h =
              (dim > 1) ? std::pow(h_face, 1.0 / (dim - 1)) : h_face;

          const double p = static_cast<double>(fe.degree);

          // Weak Neumann stabilization.
          const double beta_base = h / (p + 1.0);

          const double beta_rho = 0.01 * beta_base;
          const double beta_pi  = 0.02 * beta_base;
          const double beta_Bn  = 0.00 * beta_base;
          const double beta_p   = 0.00 * beta_base;
          const double beta_J   = 0.00 * beta_base;
          const double beta_divB = .01 * beta_base;

          fe_face_values.get_function_values(lin_solution, face_state_values);

          for (unsigned int q = 0; q < n_f_q_points; ++q)
          {
            const Tensor<1,dim> n = fe_face_values.normal_vector(q);
            const double JxW = fe_face_values.JxW(q);
            const Vector<double> &state = face_state_values[q];
            const double rho = std::max(state[0], 0.1);
            const double gamma_minus_one = mhdeq->getGamma() - 1.0;

            std::array<double, Nv> pressure_derivatives{};
            pressure_derivatives[0] =
                gamma_minus_one *
                (state[1] * state[1] + state[2] * state[2] +
                 state[3] * state[3]) /
                (2.0 * rho * rho);
            for (unsigned int k = 1; k <= 3; ++k)
              pressure_derivatives[k] =
                  -gamma_minus_one * state[k] / rho;
            for (unsigned int k = 4; k <= 6; ++k)
              pressure_derivatives[k] =
                  -gamma_minus_one * state[k];
            pressure_derivatives[7] = gamma_minus_one;

            // ------------------------------------------------------------
            // Normal derivatives of all local basis functions.
            // ------------------------------------------------------------
            for (unsigned int i = 0; i < dofs_per_cell; ++i)
              dn[i] = fe_face_values.shape_grad(i, q) * n;


            // ------------------------------------------------------------
            // Boundary stabilization.
            //
            // rho, pi, J:
            //      weak free-Neumann stabilization
            //
            // pressure:
            //      stabilize dp/dn using the linearized pressure gradient
            //
            // B:
            //      stabilize ONLY d(B.n)/dn
            //
            // This avoids directly suppressing tangential magnetic
            // components while keeping the normal magnetic field controlled.
            // ------------------------------------------------------------

            for (unsigned int i = 0; i < dofs_per_cell; ++i)
            {
              const unsigned int ci = comp[i];

              double beta_i = 0.0;

              if (ci == 0)
                beta_i = beta_rho;
              else if (ci >= 1 && ci <= 3)
                beta_i = beta_pi;
              else if (ci >= 8 && ci <= 10)
                beta_i = beta_J;

              // ----------------------------------------------------------
              // Scalar/vector components other than B:
              //
              //     beta * (du/dn)(dv/dn)
              //
              // Only identical physical components are coupled.
              // ----------------------------------------------------------
              if (beta_i != 0.0)
              {
                for (unsigned int j = 0; j < dofs_per_cell; ++j)
                {
                  if (comp[j] != ci)
                    continue;

                  cell_matrix(i,j) +=
                      beta_i * dn[i] * dn[j] * JxW;
                }
              }

              // ----------------------------------------------------------
              // Magnetic field:
              //
              //     B_n = B . n
              //
              // stabilize:
              //
              //     d(B_n)/dn
              //
              // = sum_a n_a dB_a/dn
              //
              // Therefore the coupling is n_i n_j.
              // ----------------------------------------------------------
              if (ci >= 4 && ci <= 6)
              {
                const unsigned int di = ci - 4;

                // In 2D, B_z is tangential and therefore has no
                // contribution to B.n.
                const double ni = (di < dim) ? n[di] : 0.0;

                if (ni != 0.0)
                {
                  for (unsigned int j = 0; j < dofs_per_cell; ++j)
                  {
                    const unsigned int cj = comp[j];

                    if (cj < 4 || cj > 6)
                      continue;

                    const unsigned int dj = cj - 4;
                    const double nj = (dj < dim) ? n[dj] : 0.0;

                    if (nj == 0.0)
                      continue;

                    cell_matrix(i,j) +=
                        beta_Bn *
                        ni * nj *
                        dn[i] * dn[j] *
                        JxW;
                  }
                }
              }
            }

            for (unsigned int i = 0; i < dofs_per_cell; ++i)
            {
              const double g_i = pressure_derivatives[comp[i]] * dn[i];
              if (g_i == 0.0)
                continue;

              for (unsigned int j = 0; j < dofs_per_cell; ++j)
              {
                const double g_j = pressure_derivatives[comp[j]] * dn[j];
                if (g_j == 0.0)
                  continue;

                cell_matrix(i, j) += beta_p * g_i * g_j * JxW;
              }
            }

            // ------------------------------------------------------------
            // Boundary divergence stabilization:
            //
            //     R_divB = div(B)
            //
            //     div(B) = dBx/dx + dBy/dy [+ dBz/dz]
            //
            // Penalize beta_divB * (div B)^2 on boundary faces.
            // ------------------------------------------------------------
            for (unsigned int i = 0; i < dofs_per_cell; ++i)
            {
              const unsigned int ci = comp[i];
              double divB_i = 0.0;
              if (ci >= 4 && ci <= 6)
              {
                const unsigned int a = ci - 4;
                if (a < dim)
                  divB_i = fe_face_values.shape_grad(i, q)[a];
              }

              if (divB_i == 0.0)
                continue;

              for (unsigned int j = 0; j < dofs_per_cell; ++j)
              {
                const unsigned int cj = comp[j];
                double divB_j = 0.0;
                if (cj >= 4 && cj <= 6)
                {
                  const unsigned int a = cj - 4;
                  if (a < dim)
                    divB_j = fe_face_values.shape_grad(j, q)[a];
                }
                if (divB_j == 0.0)
                  continue;

                cell_matrix(i, j) +=
                    beta_divB *
                    divB_i * divB_j *
                    JxW;
              }
            }
          }
        }

        // The transfer from local degrees of freedom into the global matrix
        // TODO: Matrix is symetric, optimalization is possible!
        constraints.distribute_local_to_global(cell_matrix,
                                               cell_rhs,
                                               local_dof_indices,
                                               system_matrix,
                                               system_rhs);
      } // end of cell loop

    // TODO: using numerical flux instead of constraints - tutorial 33

    system_matrix.compress(VectorOperation::add);
    system_rhs.compress(VectorOperation::add);
  }

  template <int dim>
  unsigned int MHDProblem<dim>::solve()
  {
    static unsigned int soverMethod = 0;
#ifdef USE_TIMER
    TimerOutput::Scope t(computing_timer, "solve");
#endif

    SolverControl solver_control(CGMmaxIt, CGMprec); // 1000, 1e-14
    switch (soverMethod)
    {
    case 0:
      try
      {
        LA::SolverCG solver(solver_control);
        LA::MPI::PreconditionJacobi preconditioner;
        LA::MPI::PreconditionJacobi::AdditionalData jacobi_data;
#ifdef USE_PETSC_LA
        // data.symmetric_operator = true;
#endif
        jacobi_data.omega = 1.1; // Relaxation factor
        preconditioner.initialize(system_matrix, jacobi_data);
        solver.solve(system_matrix, distributed_solution, system_rhs,
                     preconditioner);
        break;
      }
      catch (const std::exception &e)
      {
        soverMethod = 1;
        pcout << "WARN: Jacobi preconditioner: " << e.what() << std::endl;
      }
    case 1:
      try
      {
        LA::SolverCG solver(solver_control);
        TrilinosWrappers::PreconditionILU preconditioner;
        TrilinosWrappers::PreconditionILU::AdditionalData ilu_data;
        preconditioner.initialize(system_matrix, ilu_data);
        solver.solve(system_matrix, distributed_solution, system_rhs,
                     preconditioner);
        break;
      }
      catch (const std::exception &e)
      {
        soverMethod = 2;
        pcout << "WARN: ILU preconditioner: " << e.what() << std::endl;
      }
    case 2:
      try
      {
        LA::SolverCG solver(solver_control);
        TrilinosWrappers::PreconditionAMG preconditioner;
        TrilinosWrappers::PreconditionAMG::AdditionalData amg_data;
        amg_data.elliptic = true;
        amg_data.smoother_sweeps = 2;
        amg_data.aggregation_threshold = 0.02;
        preconditioner.initialize(system_matrix, amg_data);
        solver.solve(system_matrix, distributed_solution, system_rhs,
                     preconditioner);
        break;
      }
      catch (const std::exception &e)
      {
        soverMethod = 3;
        pcout << "WARN: AMG preconditioner: " << e.what() << std::endl;
      }
    case 3:
      try
      {
        TrilinosWrappers::SolverGMRES::AdditionalData gmres_data;
        TrilinosWrappers::SolverGMRES solver(solver_control, gmres_data);
        TrilinosWrappers::PreconditionILU preconditioner;
        TrilinosWrappers::PreconditionILU::AdditionalData ilu_data;
        preconditioner.initialize(system_matrix, ilu_data);
        solver.solve(system_matrix, distributed_solution, system_rhs,
                     preconditioner);
        break;
      }
      catch (const std::exception &e)
      {
        pcout << "WARN: GMRES solver failed: " << e.what()
              << "prec: " << CGMprec << std::endl;
        CGMprec *= 10; // try to reduce precision
        if (CGMprec > 1e-8)
          throw;
        soverMethod = 0;
        return solve();
      }
    default:
      throw std::runtime_error("Unknown solverMethod encountered");
    }

    constraints.distribute(distributed_solution);

    solution = distributed_solution;

    return solver_control.last_step();
  }

  template <int dim>
  void MHDProblem<dim>::run()
  {
    unsigned int sitr, output_counter = 0;
    unsigned int time_step = 0;
    unsigned int iter /*,linReset*/;
    //     double lastErr,err;
    // bool overflow=false;
    double sz[dim], maxSiz = 0.0;
    std::vector<unsigned int> rep(dim);

    pcout << "Initial mesh refinement..." << std::endl;
    for (unsigned int i = 0; i < dim; i++)
    {
      sz[i] = std::fabs(boxP1[i] - boxP2[i]);
      if (sz[i] > maxSiz)
        maxSiz = sz[i];
    }
    // initial refinement of the box is non-homogenous in order to have cube cells (if possible)
    for (unsigned int i = 0; i < dim; i++)
    {
      rep[i] = (unsigned int)(4 * sz[i] / maxSiz + 0.5);
      if (rep[i] == 0)
        rep[i] = 1;
    }

    GridGenerator::subdivided_hyper_rectangle(triangulation, rep, boxP1, boxP2, true); // set box and colorize boundaries
    triangulation.refine_global(initSplit);
    mhdeq->setMinh(GridTools::minimal_cell_diameter(triangulation) / FEO);
    setup_system();
    pcout << "   initial mesh, ndofs: " << dof_handler.n_dofs() << std::endl;

    auto last_n_dofs = dof_handler.n_dofs();
    pcout << "Refine gradients in initial conditions..." << std::endl;
    for (unsigned int i = 0; i < initRefin; i++)
    { // 5
      project_initial_conditions();
      // mhdeq->checkOverflow(distributed_solution,distributed_solution); //check overflow
      //(mhdeq->*(mhdeq->setEta))(distributed_solution,eta,eta_dist);
      // refine_grid_simple();  // error estimator does not work
      setShockSmoothCoef(); // set refinement coeficients
      refine_grid_rule();
      pcout << "   " << i << ". initial refinement, ndofs: "
            << dof_handler.n_dofs() << std::endl;
      if (last_n_dofs == dof_handler.n_dofs())
        break;
      last_n_dofs = dof_handler.n_dofs();
    }
    pcout << "   Number of active cells:       "
          << triangulation.n_active_cells() << std::endl;
    pcout << "   Number of degrees of freedom: "
          << dof_handler.n_dofs() << std::endl;
    pcout << "   Setting initial conditions..." << std::endl;

    project_initial_conditions();
    // mhdeq->checkOverflow(distributed_solution,distributed_solution); //check overflow
    corrections();
    //(mhdeq->*(mhdeq->setEta))(distributed_solution,eta,eta_dist);
    // mhdeq->checkDt(solution);         // find and set dt
    mhdeq->setNewDt();

    pcout << "   First output." << std::endl;
    old_solution = solution;
    setShockSmoothCoef(); // set refinement coeficients
    output_results(output_counter++, 0.0);
    double time;
    mhdeq->setTimeRef(&time);
    for (time = 0.0; time < totalTime;)
    {
      if (time_step % 10 == 0)
        pcout << "Time: " << time << ", time step: " << time_step << std::endl;

      lin_solution = old_solution;
      // 	residue=9e99;
      // lastErr=9e99;
      // linReset=iter=sitr=0;
      /*
      for(;;){ // linearization - do one time step
          assemble_system(iter);
          sitr += solve();
          //overflow=mhdeq->checkOverflow(distributed_solution,old_solution);
          corrections();
          //solution=distributed_solution;
          //mhdeq->checkDt(solution);
          system_rhs=lin_solution;
          system_rhs-=distributed_solution;
          err=system_rhs.linfty_norm();//norm_sqr();
          if (err<linPrec) break;  //linfty_norm
          if ((err>8.*lastErr && iter>1) || false){                 // linearization do not converge
            //if (err<1e-7*dof_handler.n_dofs()) break; // still ok error...
            mhdeq->setDt(mhdeq->getDt()*0.5);
            lin_solution=old_solution;
            iter=sitr=0;
            lastErr=9e99;
            linReset++;
            pcout<< linReset<<" linearization reset. dt= "<<mhdeq->getDt()<<std::endl;
            if (linReset>=7){
              pcout<< "Linearization do not converge."<<std::endl;
              return;
            }
            continue;
          }

          lastErr=err;
          iter++;
          if (iter>=linmaxIt) break;
          solution.swap(lin_solution);
          //pcout<<sitr<<" ";
//             pcout<< "---t: " << time<<" it: "<<iter<<" cgm:"<<sitr
//                  << " res: "<<err<<
//                  " vmax="<<mhdeq->getVmax()<<" "<<overflow<<std::endl;
      }
      */
      skipped_cell_assemblies = 0;
      total_cell_assemblies = 0;
      (this->*timeStepInt)(iter, sitr);

      const unsigned int global_skipped_cell_assemblies =
          Utilities::MPI::sum(skipped_cell_assemblies, mpi_communicator);
      const unsigned int global_total_cell_assemblies =
          Utilities::MPI::sum(total_cell_assemblies, mpi_communicator);
      const double skipped_percentage =
          global_total_cell_assemblies == 0
              ? 0.0
              : 100.0 * global_skipped_cell_assemblies /
                    global_total_cell_assemblies;

      //(mhdeq->*(mhdeq->setEta))(distributed_solution,eta,eta_dist);
      // mhdeq->checkDt(solution);
      if (time_step % 1 == 0)
        pcout << "l. it.: " << iter+1 << " s. it.:" << sitr
              << " dt=" << mhdeq->getDt()
              << " vmax=" << mhdeq->getVmax()
              << " Etamax=" << mhdeq->getEtaMax()
              << " skipped=" << skipped_percentage << "% ("
              << global_skipped_cell_assemblies << "/"
              << global_total_cell_assemblies << " cell assemblies)"
              << std::endl;

      if (output_counter * outputFreq <= time)
      {
        pcout << output_counter << ". output" << std::endl;
        // setShockSmoothCoef(); // set refinement coeficients
        output_results(output_counter++, time);
      }

      time_step++;
      time += mhdeq->getDt();
      mhdeq->setNewDt();

      if (time_step % 5 == 0)
      {
        setShockSmoothCoef(); // set refinement coeficients
        refine_grid_rule();
        void_step(); // clean div B
        corrections();
        /*distributed_solution=solution;
        mhdeq->checkOverflow(distributed_solution,solution);
        old_solution=distributed_solution;
        (mhdeq->*(mhdeq->setEta))(distributed_solution,eta,eta_dist);*/
        pcout << "   refinement, ndofs: " << dof_handler.n_dofs() << std::endl;
        continue;
      }

      old_solution = solution;
    }
  }

  template <int dim>
  void MHDProblem<dim>::thetaMethod(unsigned int &iter, unsigned int &sitr)
  {
    lin_solution = old_solution;
    iter = sitr = 0;
    for (;;)
    { // linearization
      assemble_system(iter > 0, true);
      sitr += solve();
      corrections();
      system_rhs = lin_solution;
      system_rhs -= distributed_solution;
      double err = system_rhs.linfty_norm(); // norm_sqr();
      if (err < linPrec) break; // linfty_norm  || (sitr - lastSitr) < 3
      iter++;
      if (iter >= linmaxIt)
        break;
      solution.swap(lin_solution);
    }
  }

  template <int dim>
  void MHDProblem<dim>::DIRKmethod(unsigned int &iter, unsigned int &sitr)
  {
    lin_solution = old_solution;
    iter = sitr = 0;
    for (int i = 0; i < mhdeq->DIRK.maxStage; i++)
    {
      // pcout<<"DIRK stage: "<<i<<"\n";
      mhdeq->setDIRKStage(i);
      bool first_iteration_in_stage = true;
      for (;;)
      { // linearization
        // pcout<<"lin. step: "<<iter<<"\n";
        assemble_system(!first_iteration_in_stage, true);
        first_iteration_in_stage = false;
        sitr += solve();
        corrections();
        system_rhs = lin_solution;
        system_rhs -= distributed_solution;
        double err = system_rhs.linfty_norm(); // norm_sqr();
        if (err < linPrec) break; // linfty_norm  || (sitr - lastSitr) < 3
        iter++;
        if (iter >= linmaxIt)
          break;
        solution.swap(lin_solution);
      }
      DIRK[i] = solution;
    }
    //     output_results(1);
    //     pcout<<iter<<" lin it, DIRK end stage: "<<mhdeq->DIRK.maxStage<<"\n";
    mhdeq->setDIRKStage(mhdeq->DIRK.maxStage);
    assemble_system();
    sitr += solve();
    corrections();
    //     output_results(2);
  }

  template <int dim>
  void MHDProblem<dim>::void_step() // perform one time step with dt=0
  {                                 // Calculate current density and clean div B
    old_solution = solution;
    lin_solution = old_solution;
    mhdeq->setDt(0.0);
    if (intMethod != 0)
      mhdeq->setDIRKStage(0);
    assemble_system();
    solve();
    // mhdeq->checkOverflow(distributed_solution,old_solution);
    solution = distributed_solution;
    //(mhdeq->*(mhdeq->setEta))(distributed_solution,eta,eta_dist);
    // mhdeq->checkDt(solution);
    mhdeq->setNewDt();
  }

  template <int dim>
  void MHDProblem<dim>::corrections()
  {
#ifdef USE_TIMER
    TimerOutput::Scope t(computing_timer, "corrections");
#endif

    double *weights = mhdeq->getWeights();
    QGaussLobatto<dim> quadrature(FEO + gausIntOrd);
    FEValues<dim> fe_values(fe, quadrature,
                            update_values | update_JxW_values);
    const unsigned int dofs_per_cell = fe_values.dofs_per_cell,
                       n_q_points = fe_values.n_quadrature_points;
    std::vector<Vector<double>> lv(n_q_points, Vector<double>(Nv));

    const auto violates_floors = [](const Vector<double> &state) {
      for (unsigned int k = 0; k < Nv; ++k)
        if (!std::isfinite(state[k]))
          return true;

      if (state[0] < 0.1)
        return true;
      const double kinetic =
          0.5 * (state[1] * state[1] + state[2] * state[2] +
                 state[3] * state[3]) /
          state[0];
      const double magnetic =
          0.5 * (state[4] * state[4] + state[5] * state[5] +
                 state[6] * state[6]);
      return state[7] - (kinetic + magnetic) < 1e-6;
    };

    bool local_needs_correction = false;
    typename DoFHandler<dim>::active_cell_iterator
        cell = dof_handler.begin_active(),
        endc = dof_handler.end();
    for (; cell != endc && !local_needs_correction; ++cell)
      if (cell->is_locally_owned())
      {
        fe_values.reinit(cell);
        fe_values.get_function_values(solution, lv);

        for (unsigned int p = 0; p < n_q_points; ++p)
          if (violates_floors(lv[p]))
          {
            local_needs_correction = true;
            break;
          }
      }

    const unsigned int needs_correction =
        Utilities::MPI::max(local_needs_correction ? 1U : 0U,
                            mpi_communicator);
    if (needs_correction == 0)
      return;

    std::vector<types::global_dof_index> local_dof_indices(dofs_per_cell);
    Vector<double> cell_rhs(dofs_per_cell);
    FullMatrix<double> cell_matrix(dofs_per_cell, dofs_per_cell);
    std::vector<double> shape_values(dofs_per_cell);
    std::vector<unsigned int> comp(dofs_per_cell);
    for (unsigned int i = 0; i < dofs_per_cell; ++i)
      comp[i] = fe.system_to_component_index(i).first;

    system_matrix = 0.0;
    system_rhs = 0.0;
    cell = dof_handler.begin_active();
    for (; cell != endc; ++cell)
      if (cell->is_locally_owned())
      {
        fe_values.reinit(cell);
        fe_values.get_function_values(solution, lv);

        cell_rhs = 0;
        cell_matrix = 0;

        for (unsigned int p = 0; p < n_q_points; ++p)
        {
          double corrected_values[Nv];
          for (unsigned int k = 0; k < Nv; ++k)
            corrected_values[k] = lv[p][k];

          corrected_values[0] = std::max(corrected_values[0], 0.1);
          const double kinetic =
              0.5 * (corrected_values[1] * corrected_values[1] +
                     corrected_values[2] * corrected_values[2] +
                     corrected_values[3] * corrected_values[3]) /
              lv[p][0];
          const double magnetic =
              0.5 * (corrected_values[4] * corrected_values[4] +
                     corrected_values[5] * corrected_values[5] +
                     corrected_values[6] * corrected_values[6]);
          const double energy = kinetic + magnetic;
          if (corrected_values[7] - energy < 1e-6)
            corrected_values[7] = energy + 1e-6;

          const double JxW = fe_values.JxW(p);
          for (unsigned int i = 0; i < dofs_per_cell; ++i)
            shape_values[i] = fe_values.shape_value(i, p);

          for (unsigned int i = 0; i < dofs_per_cell; ++i)
          {
            const unsigned int ci = comp[i];
            const double weighted_JxW = weights[ci] * JxW;
            cell_rhs(i) += corrected_values[ci] * shape_values[i] *
                           weighted_JxW;

            for (unsigned int j = 0; j < dofs_per_cell; ++j)
              if (comp[j] == ci)
                cell_matrix(i, j) += shape_values[i] * shape_values[j] *
                                     weighted_JxW;
          }
        }

        cell->get_dof_indices(local_dof_indices);
        constraints.distribute_local_to_global(cell_matrix,
                                               cell_rhs,
                                               local_dof_indices,
                                               system_matrix,
                                               system_rhs);
      }
    system_matrix.compress(VectorOperation::add);
    system_rhs.compress(VectorOperation::add);

    solve();
  }

} // end of namespace mhd
