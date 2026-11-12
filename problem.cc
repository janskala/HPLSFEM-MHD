#include <iostream>
#include <cstdio>
#include <algorithm>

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
  void MHDProblem<dim>::assemble_system()
  {
#ifdef USE_TIMER
    TimerOutput::Scope t(computing_timer, "assembly");
#endif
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
                                     update_values | update_gradients | update_quadrature_points |
                                         update_normal_vectors | update_JxW_values);

    const unsigned int dofs_per_cell = fe.dofs_per_cell;
    const unsigned int n_q_points = quadrature_formula.size();
    const unsigned int n_f_q_points = face_quadrature_formula.size();

    Vector<double> cell_rhs_lin(Ne);
    FullMatrix<double> cell_matrix(dofs_per_cell, dofs_per_cell);
    Vector<double> cell_rhs(dofs_per_cell);

    mhdeq->reinitFEval(dofs_per_cell);
    operator_matrixes.resize(dofs_per_cell);
    for (unsigned int i = 0; i < dofs_per_cell; i++)
      operator_matrixes[i].reinit(Ne, Nv);

    std::vector<Vector<double>> old_sv(n_q_points, Vector<double>(Nv));
    std::vector<Vector<double>> lin_sv(n_q_points, Vector<double>(Nv));
    std::vector<Vector<double>> dirk1v(n_q_points, Vector<double>(Nv));
    std::vector<Vector<double>> dirk2v(n_q_points, Vector<double>(Nv));
    std::vector<Vector<double>> dirk3v(n_q_points, Vector<double>(Nv));

    std::vector<std::vector<Tensor<1, dim>>> old_sg(n_q_points,
                                                    std::vector<Tensor<1, dim>>(Nv));
    std::vector<std::vector<Tensor<1, dim>>> lin_sg(n_q_points,
                                                    std::vector<Tensor<1, dim>>(Nv));
    std::vector<std::vector<Tensor<1, dim>>> dirk1g(n_q_points,
                                                    std::vector<Tensor<1, dim>>(Nv));
    std::vector<std::vector<Tensor<1, dim>>> dirk2g(n_q_points,
                                                    std::vector<Tensor<1, dim>>(Nv));
    std::vector<std::vector<Tensor<1, dim>>> dirk3g(n_q_points,
                                                    std::vector<Tensor<1, dim>>(Nv));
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

    std::vector<Vector<double>> old_svf(n_f_q_points, Vector<double>(Nv));
    std::vector<Vector<double>> lin_svf(n_f_q_points, Vector<double>(Nv));
    std::vector<Vector<double>> dirk1vf(n_f_q_points, Vector<double>(Nv));
    std::vector<Vector<double>> dirk2vf(n_f_q_points, Vector<double>(Nv));
    std::vector<Vector<double>> dirk3vf(n_f_q_points, Vector<double>(Nv));

    std::vector<std::vector<Tensor<1, dim>>> old_sgf(n_f_q_points,
                                                     std::vector<Tensor<1, dim>>(Nv));
    std::vector<std::vector<Tensor<1, dim>>> lin_sgf(n_f_q_points,
                                                     std::vector<Tensor<1, dim>>(Nv));
    std::vector<std::vector<Tensor<1, dim>>> dirk1gf(n_f_q_points,
                                                     std::vector<Tensor<1, dim>>(Nv));
    std::vector<std::vector<Tensor<1, dim>>> dirk2gf(n_f_q_points,
                                                     std::vector<Tensor<1, dim>>(Nv));
    std::vector<std::vector<Tensor<1, dim>>> dirk3gf(n_f_q_points,
                                                     std::vector<Tensor<1, dim>>(Nv));
    std::vector<Vector<double>> *pVecVecf[5];
    std::vector<std::vector<Tensor<1, dim>>> *pVecTenf[5];
    pVecVecf[0] = &old_svf;
    pVecVecf[1] = &lin_svf;
    pVecVecf[2] = &dirk1vf;
    pVecVecf[3] = &dirk2vf;
    pVecVecf[4] = &dirk3vf;

    pVecTenf[0] = &old_sgf;
    pVecTenf[1] = &lin_sgf;
    pVecTenf[2] = &dirk1gf;
    pVecTenf[3] = &dirk2gf;
    pVecTenf[4] = &dirk3gf;

    //     std::vector<Vector<double> >  cell_residue(n_q_points, Vector<double>(Nv));

    //     std::vector<double>  eta_v(n_q_points);
    //     std::vector<Tensor<1,dim> >  eta_g(n_q_points);
    //     std::vector<double>  eta_vf(n_f_q_points);
    //     std::vector<Tensor<1,dim> >  eta_gf(n_f_q_points);

    std::vector<types::global_dof_index> local_dof_indices(dofs_per_cell);

    // typename MHDequations<dim>::RightHandSide      right_hand_side;
    std::vector<Vector<double>> rhs_values(n_q_points, Vector<double>(Ne));
    std::vector<Vector<double>> init_values(n_q_points, Vector<double>(Nv));
    // std::vector<Vector<double> > feval(n_q_points, Vector<double>(4));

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

        cell_matrix = 0;
        cell_rhs = 0;

        fe_values.reinit(cell);
        //         fes_values.reinit(cells);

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
        double w_e = .0;
        double vmamax = 0.0;
        double etaDt = 1e99;
        double etaMax = 0.0;
        double meanJ = 0.0;
        double GJ = 0.0;
        const double eta_ref = 1e-4;
        const double h = cell->diameter();

        for (unsigned int q_point = 0; q_point < n_q_points; ++q_point)
        {
          mhdeq->set_state_vector_for_qp(pVecVec, pVecTen, q_point);
          vmamax = std::max(vmamax, mhdeq->getVma());
          etaDt = std::min(etaDt, mhdeq->getEtaDt());
          etaMax = std::max(etaMax, mhdeq->getEta());
          double J = 0.0;
          for (unsigned int i = 0; i < 3; i++)
          {
            J += std::pow(old_sv[q_point][8 + i], 2);
            for (unsigned int j = 0; j < dim; j++)
            {
              double g = old_sg[q_point][1 + i][j];
              w_e = g * g; // momentum grad
              g = old_sg[q_point][8 + i][j];
              GJ += g * g;
            }
          }
          meanJ += J;
        }
        meanJ = std::clamp(std::pow(1 + meanJ / n_q_points, 0.125), 1.0, 4.0);

        // characteristic timestep
        double dtK = 0.5 * h / (vmamax + 1e-10);
        dtK = std::min(dtK, etaDt);
        double rK = std::min(1.0, mhdeq->getDt() / dtK);

        // new resistive weighting
        double eta_ratio = std::min(1.0, etaMax / eta_ref);
        double sK = std::pow(rK, 0.25) * std::pow(1.0 + 0.4 * std::log(eta_ratio), 0.5);
        sK = std::clamp(sK, 1.0, 4.0);

        // gradient normalization
        const double C_thr = 2.0;
        double grad_metric = w_e * h;
        grad_metric = 0.0;  // grad_metric>C_thr?grad_metric-C_thr:0.0;
        double CJ = GJ * h; // curvature of J
        CJ = 0.0;           // CJ>C_thr? CJ-C_thr : 0.0;

        // final weight: favor stronger weighting for smaller elements, but clamp
        const double alpha = 0.02;
        w_e = std::pow(2.0, alpha * (static_cast<double>(cell->level()) - 6));
        w_e = std::clamp(w_e, 0.9, 1.1);

        for (unsigned int q_point = 0; q_point < n_q_points; ++q_point)
        {
          mhdeq->set_state_vector_for_qp(pVecVec, pVecTen, q_point);
          mhdeq->dumpenOsc(unsigned(cell->level()) == meshMaxLev, shockIndicator(cellNo) > meshRefGrad);
          mhdeq->setFEvals(fe_values, q_point);
          mhdeq->calucate_matrix_rhs(operator_matrixes, cell_rhs_lin);

          for (unsigned int i = 0; i < fe.dofs_per_cell; i++)
          {
            for (unsigned int j = 0; j < fe.dofs_per_cell; j++)
            {
              // if (mhdeq->isDiagonal() && i!=j) continue;
              for (unsigned int k = 0; k < Nv; k++)
              {
                for (unsigned int l = 0; l < Nv; l++)
                {
                  for (unsigned int m = 0; m < Ne; m++)
                  {
                    cell_matrix(i, j) +=
                        operator_matrixes[i](m, k) *
                        operator_matrixes[j](m, l) *
                        weights[m] * fe_values.JxW(q_point) * w_e;
                  }
                }
              }
            }
            // Assembling the right hand side
            for (unsigned int k = 0; k < Nv; k++)
            {
              for (unsigned int l = 0; l < Ne; l++)
                cell_rhs(i) += operator_matrixes[i](l, k) *
                               (rhs_values[q_point](l) + cell_rhs_lin(l)) *
                               weights[l] * fe_values.JxW(q_point) * w_e;
            }

          } // end of i-loop
        } // end of q-points
        // Boundary conditions
        std::vector<double> dn(dofs_per_cell);
        std::vector<unsigned int> comp(dofs_per_cell);
        for (unsigned int i = 0; i < dofs_per_cell; ++i)
          comp[i] = fe.system_to_component_index(i).first;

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
          const double beta_Bn  = 0.01 * beta_base;
          const double beta_U   = 0.01 * beta_base;
          const double beta_J   = 0.02 * beta_base;

          for (unsigned int q = 0; q < n_f_q_points; ++q)
          {
            const Tensor<1,dim> n = fe_face_values.normal_vector(q);
            const double JxW = fe_face_values.JxW(q);

            // ------------------------------------------------------------
            // Normal derivatives of all local basis functions.
            // ------------------------------------------------------------
            for (unsigned int i = 0; i < dofs_per_cell; ++i)
              dn[i] = fe_face_values.shape_grad(i, q) * n;


            // ------------------------------------------------------------
            // Boundary stabilization.
            //
            // rho, pi, U, J:
            //      weak free-Neumann stabilization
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
              else if (ci == 7)
                beta_i = beta_U;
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
          }
        }

        /*
           for (unsigned int face_number=0; face_number<GeometryInfo<dim>::faces_per_cell; ++face_number)
           if (cell->face(face_number)->at_boundary() && !mhdeq->isDiagonal()){
           fe_face_values.reinit(cell, face_number);
        //                 fes_face_values.reinit(cells, face_number);

        fe_face_values.get_function_values(old_solution, old_svf);
        fe_face_values.get_function_gradients(old_solution, old_sgf);
        fe_face_values.get_function_values(lin_solution, lin_svf);
        fe_face_values.get_function_gradients(lin_solution, lin_sgf);
        for(int i=0; i<=mhdeq->DIRK.stage; i++){
        fe_face_values.get_function_values(DIRK[i], *(pVecVecf[2+i]));
        fe_face_values.get_function_gradients(DIRK[i], *(pVecTenf[2+i]));
        }

                mhdeq->rhs.vector_value_list(fe_face_values.get_quadrature_points(),
                                            rhs_values);
                initial_values->vector_value_list(fe_face_values.get_quadrature_points(),
                                            init_values);

                for(unsigned int q_point=0; q_point<n_f_q_points; ++q_point){
                  mhdeq->setFEvals(fe_face_values,q_point); // call it before BC

                  // get pointer to function which setup BC for given type defined in params
                  int bi = cell->face(face_number)->boundary_id();
                  const Tensor<1,dim> &nrm=fe_face_values.normal_vector(q_point);
                  const Point<dim> &pt=fe_face_values.quadrature_point(q_point);
                  // call BC function and setup state vectors
                  (mhdeq->*(mhdeq->BCp[BCmap[bi] ])) (
                              pVecVecf,pVecTenf, init_values,
                              nrm, pt, q_point);

                  mhdeq->setFEvals(fe_face_values,q_point);
                  mhdeq->calucate_matrix_rhs(operator_matrixes,cell_rhs_lin);

                  for(unsigned int i=0; i<fe.dofs_per_cell; i++){ // unfortunately we have to go all over the dofs_per_cell
                    for(unsigned int j=0; j<fe.dofs_per_cell; j++){ //   dofs_per_face does not cointain proper basis fce
                      for(unsigned int k=0; k<Nv; k++){
                        for(unsigned int l=0; l<Nv; l++){
                            for(unsigned int m=0; m<Ne; m++){
                              cell_matrix(i,j) +=
                                  operator_matrixes[i](m,k)*
                                  operator_matrixes[j](m,l)*
                                  weights[m]*fe_face_values.JxW(q_point)*w_e; // /cell->diameter()
                          }
                        }
                      }
                    }
                    // Assembling the right hand side
                    for(unsigned int k=0; k<Nv; k++){
                      for(unsigned int l=0; l<Ne; l++)
                        cell_rhs(i) += operator_matrixes[i](l,k)*
                              (rhs_values[q_point](l)+cell_rhs_lin(l))*
                              weights[l]*fe_face_values.JxW(q_point)*w_e; // /cell->diameter()
                      }

                  }  // end of i
                }  // end of q_point
            } // end of boundary
            */
        //}  // no linearization condition

        // The transfer from local degrees of freedom into the global matrix
        cell->get_dof_indices(local_dof_indices); // TODO: Matrix is symetric, optimalization is possible!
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
      (this->*timeStepInt)(iter, sitr);
      //(mhdeq->*(mhdeq->setEta))(distributed_solution,eta,eta_dist);
      // mhdeq->checkDt(solution);
      if (time_step % 1 == 0)
        pcout << "l. it.: " << iter << " s. it.:" << sitr << " dt=" << mhdeq->getDt() << " vmax=" << mhdeq->getVmax() << " Etamax=" << mhdeq->getEtaMax() << std::endl;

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
    unsigned int lastSitr = 0;
    for (;;)
    { // linearization
      assemble_system();
      sitr += solve();
      corrections();
      system_rhs = lin_solution;
      system_rhs -= distributed_solution;
      double err = system_rhs.linfty_norm(); // norm_sqr();
      if (err < linPrec || (sitr - lastSitr) < 3)
        break; // linfty_norm
      iter++;
      if (iter >= linmaxIt)
        break;
      lastSitr = sitr;
      solution.swap(lin_solution);
    }
  }

  template <int dim>
  void MHDProblem<dim>::DIRKmethod(unsigned int &iter, unsigned int &sitr)
  {
    lin_solution = old_solution;
    iter = sitr = 0;
    unsigned int lastSitr = 0;
    for (int i = 0; i < mhdeq->DIRK.maxStage; i++)
    {
      // pcout<<"DIRK stage: "<<i<<"\n";
      mhdeq->setDIRKStage(i);
      for (;;)
      { // linearization
        // pcout<<"lin. step: "<<iter<<"\n";
        assemble_system();
        sitr += solve();
        corrections();
        system_rhs = lin_solution;
        system_rhs -= distributed_solution;
        double err = system_rhs.linfty_norm(); // norm_sqr();
        if (err < linPrec || (sitr - lastSitr) < 3)
          break; // linfty_norm
        iter++;
        if (iter >= linmaxIt)
          break;
        lastSitr = sitr;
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
    double RHSvalue, Uk, Um, buf;
    double *weights = mhdeq->getWeights();
    QGaussLobatto<dim> quadrature(FEO + gausIntOrd); // QGaussLobatto<dim>  -- qps are in interpolation points
    FEValues<dim> fe_values(fe, quadrature,
                            update_values | // update_gradients |
                                update_quadrature_points | update_JxW_values);
    const unsigned int dofs_per_cell = fe_values.dofs_per_cell,
                       n_q_points = fe_values.n_quadrature_points;
    std::vector<types::global_dof_index> local_dof_indices(dofs_per_cell);
    Vector<double> cell_rhs(dofs_per_cell);
    FullMatrix<double> cell_matrix(dofs_per_cell, dofs_per_cell);
    std::vector<Vector<double>> ov(n_q_points, Vector<double>(Nv));
    std::vector<Vector<double>> lv(n_q_points, Vector<double>(Nv));

    system_matrix = 0.0;
    system_rhs = 0.0;
    typename DoFHandler<dim>::active_cell_iterator
        cell = dof_handler.begin_active(),
        endc = dof_handler.end();
    for (; cell != endc; ++cell)
      if (cell->is_locally_owned())
      {
        fe_values.reinit(cell);

        fe_values.get_function_values(old_solution, ov);
        fe_values.get_function_values(solution, lv);

        cell_rhs = 0;
        cell_matrix = 0;

        for (unsigned int p = 0; p < n_q_points; ++p)
        {

          for (const unsigned int i : fe_values.dof_indices())
          {
            for (const unsigned int j : fe_values.dof_indices())
            { // Assemble system for identity operator
              for (unsigned int k = 0; k < Nv; k++)
              {
                cell_matrix(i, j) += fe_values.shape_value_component(i, p, k) *
                                     fe_values.shape_value_component(j, p, k) *
                                     weights[k] * fe_values.JxW(p);
              }
            }
            for (unsigned int k = 0; k < Nv; k++)
            { // Check values for underflow (density and pressue)
              switch (k)
              {
              case 0: // density
                RHSvalue = lv[p][k];
                if (RHSvalue < 0.1)
                  RHSvalue = 0.1;
                break;
              case 7: // pressure
                RHSvalue = lv[p][k];
                Uk = (lv[p][1] * lv[p][1] + lv[p][2] * lv[p][2] + lv[p][3] * lv[p][3]) / (lv[p][0]);
                Um = lv[p][4] * lv[p][4] + lv[p][5] * lv[p][5] + lv[p][6] * lv[p][6];
                buf = Um + Uk;
                if ((RHSvalue - buf) < 1e-6)
                  RHSvalue = buf + 1e-6;
                break;
                //                   case 1:
                //                   case 2:
                //                   case 3:
                //                   case 4:
                //                   case 5:
                //                   case 6:
                //                   case 8:
                //                   case 9:
                //                   case 10:
              case 11:
                if (lv[p][k] < 0.0)
                  RHSvalue = 0.0;
                else
                  RHSvalue = lv[p][k];
                break;
              default:
                RHSvalue = lv[p][k];
                break;
              }
              cell_rhs(i) += RHSvalue *
                             fe_values.shape_value_component(i, p, k) *
                             weights[k] * fe_values.JxW(p);
            }

          } // end of i-loop
        } // end of p-loop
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
