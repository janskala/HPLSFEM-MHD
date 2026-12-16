#include <iostream>
#include <cstdio>
#include <algorithm>
#include <cmath>
#include <limits>
#include <fstream>
#include <filesystem>

#include "problem.h"
#include "lifted_mhd.h"

namespace mhd
{
  template <int dim> // One dimension - all MHD variables are aproximated by Lagrange elements
  MHDProblem<dim>::MHDProblem(Params &pars) : mpi_communicator(MPI_COMM_WORLD),
                                              parameters(pars),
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
      incrementalAssembly =
          pars.prm.get_bool("Incremental assembly");
      incrementalAssemblyTolerance =
          pars.prm.get_double("Incremental assembly tolerance");
      pars.prm.enter_subsection("LS weights");
      jEtaBoost = pars.prm.get_double("J eta boost");
      jEtaReference = pars.prm.get_double("J eta reference");
      pars.prm.leave_subsection();
      checkpointSavePeriod =
          pars.prm.get_double("Checkpoint save period");
      startStateFile =
          pars.prm.get("Start state");
      gausIntOrd = pars.prm.get_integer("Gauss int ord");
      intMethod = pars.prm.get_integer("Time integration");
      rosenbrockMaxDt = pars.prm.get_double("Rosenbrock max timestep");
      rosenbrockReferenceDt =
          pars.prm.get_double("Rosenbrock boundary reference timestep");
      rosenbrockRelativeTolerance =
          pars.prm.get_double("Rosenbrock relative tolerance");
      rosenbrockAbsoluteTolerance =
          pars.prm.get_double("Rosenbrock absolute tolerance");
      rosenbrockConstraintTolerance =
          pars.prm.get_double("Rosenbrock constraint tolerance");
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
    const std::array<unsigned int, 6> boundary_types =
        pars.getBoundaryTypes();
    for (unsigned int side = 0; side < boundary_types.size(); ++side)
      boundary_conditions[side] = makeBoundaryCondition<dim>(boundary_types[side]);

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
    cellAssemblyCache.clear();
    cellAssemblyCacheValid = false;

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
    residue.reinit(locally_owned_dofs, mpi_communicator);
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
  void MHDProblem<dim>::save_state(const double time,
                                   const unsigned int time_step,
                                   const unsigned int output_counter)
  {
    const std::string checkpoint =
        "results/checkpoint-" +
        Utilities::int_to_string(time_step, 8);
    std::filesystem::create_directories("results");

    std::vector<const LA::MPI::Vector *> vectors;
    vectors.push_back(&solution);
    vectors.push_back(&old_solution);
    SolutionTransfer<dim, LA::MPI::Vector> solution_transfer(dof_handler);
    solution_transfer.prepare_for_serialization(vectors);
    triangulation.save(checkpoint + ".mesh");

    if (Utilities::MPI::this_mpi_process(mpi_communicator) == 0)
    {
      const std::string temporary = checkpoint + ".metadata.tmp";
      std::ofstream file(temporary, std::ios::binary);
      AssertThrow(file,
                  ExcMessage("Could not write native state metadata."));
      const uint32_t magic = 0x484d4453U;
      const uint32_t version = 1;
      const double dt = mhdeq->getDt();
      file.write(reinterpret_cast<const char *>(&magic), sizeof(magic));
      file.write(reinterpret_cast<const char *>(&version), sizeof(version));
      file.write(reinterpret_cast<const char *>(&time), sizeof(time));
      file.write(reinterpret_cast<const char *>(&dt), sizeof(dt));
      file.write(reinterpret_cast<const char *>(&time_step), sizeof(time_step));
      file.write(reinterpret_cast<const char *>(&output_counter),
                 sizeof(output_counter));
      file.close();
      std::filesystem::rename(temporary, checkpoint + ".metadata");
    }
    pcout << "Checkpoint saved: " << checkpoint << std::endl;
  }

  template <int dim>
  bool MHDProblem<dim>::load_state()
  {
    const std::string metadata = startStateFile + ".metadata";
    if (!std::filesystem::exists(metadata))
    {
      pcout << "Start state checkpoint not found: " << startStateFile
            << ". Starting from time zero." << std::endl;
      return false;
    }

    double time = 0.0;
    double dt = 1e-6;
    unsigned int time_step = 0;
    unsigned int output_counter = 0;
    if (Utilities::MPI::this_mpi_process(mpi_communicator) == 0)
    {
      std::ifstream file(metadata, std::ios::binary);
      AssertThrow(file,
                  ExcMessage("Could not read native state metadata."));
      uint32_t magic = 0;
      uint32_t version = 0;
      file.read(reinterpret_cast<char *>(&magic), sizeof(magic));
      file.read(reinterpret_cast<char *>(&version), sizeof(version));
      AssertThrow(magic == 0x484d4453U && version == 1,
                  ExcMessage("Unsupported native state checkpoint format."));
      file.read(reinterpret_cast<char *>(&time), sizeof(time));
      file.read(reinterpret_cast<char *>(&dt), sizeof(dt));
      file.read(reinterpret_cast<char *>(&time_step), sizeof(time_step));
      file.read(reinterpret_cast<char *>(&output_counter),
                 sizeof(output_counter));
    }

    MPI_Bcast(&time, 1, MPI_DOUBLE, 0, mpi_communicator);
    MPI_Bcast(&dt, 1, MPI_DOUBLE, 0, mpi_communicator);
    MPI_Bcast(&time_step, 1, MPI_UNSIGNED, 0, mpi_communicator);
    MPI_Bcast(&output_counter, 1, MPI_UNSIGNED, 0, mpi_communicator);

    LA::MPI::Vector solution_owned;
    LA::MPI::Vector old_solution_owned;
    solution_owned.reinit(locally_owned_dofs, mpi_communicator);
    old_solution_owned.reinit(locally_owned_dofs, mpi_communicator);
    std::vector<LA::MPI::Vector *> vectors;
    vectors.push_back(&solution_owned);
    vectors.push_back(&old_solution_owned);
    SolutionTransfer<dim, LA::MPI::Vector> solution_transfer(dof_handler);
    solution_transfer.deserialize(vectors);

    solution.reinit(locally_owned_dofs, locally_relevant_dofs, mpi_communicator);
    old_solution.reinit(locally_owned_dofs, locally_relevant_dofs, mpi_communicator);
    solution = solution_owned;
    old_solution = old_solution_owned;
    solution.update_ghost_values();
    old_solution.update_ghost_values();

    restoredTime = time;
    restoredDt = dt;
    restoredTimeStep = time_step;
    restoredOutputCounter = output_counter;
    mhdeq->setDt(dt);
    pcout << "Checkpoint restored: " << startStateFile
          << " at time " << time
          << ", time step " << time_step << std::endl;
    return true;
  }

  template <int dim>
  void MHDProblem<dim>::assemble_system(
      const bool estimate_dt,
      const bool reuse_cell_contributions)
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

    std::vector<Vector<double>> face_state_values(n_f_q_points,
                                                   Vector<double>(Nv));
    std::vector<unsigned int> comp(dofs_per_cell);
    std::vector<std::array<double, Ne>> weighted_operator_values(
        dofs_per_cell);
    for (unsigned int i = 0; i < dofs_per_cell; ++i)
      comp[i] = fe.system_to_component_index(i).first;

    const bool reuse_cached_contributions =
        incrementalAssembly && reuse_cell_contributions &&
        cellAssemblyCacheValid;
    if (!reuse_cached_contributions)
    {
      system_matrix = 0.0;
      system_rhs = 0.0;
      cellAssemblyCache.clear();
      cellAssemblyCacheValid = false;
    }

    unsigned int locally_reused_cells = 0;
    unsigned int locally_assembled_cells = 0;

    // Now we can begin with the loop over all cells:
    typename DoFHandler<dim>::active_cell_iterator cell = dof_handler.begin_active(),
                                                   endc = dof_handler.end(); //,
                                                                             //                                                    cells = dof_handler_s.begin_active();
    for (; cell != endc; ++cell)
      if (cell->is_locally_owned())
      {
        cell->get_dof_indices(local_dof_indices);
        CellAssemblyCache *cached_cell = nullptr;
        if (reuse_cached_contributions)
        {
          const auto cache_entry = cellAssemblyCache.find(cell->id());
          AssertThrow(cache_entry != cellAssemblyCache.end(),
                      ExcMessage("Missing cached contribution for active cell."));
          cached_cell = &cache_entry->second;
          AssertThrow(cached_cell->dof_indices == local_dof_indices &&
                          cached_cell->state.size() == local_dof_indices.size(),
                      ExcMessage("Cached cell assembly data no longer matches the mesh."));

          double max_state_change = 0.0;
          double max_state_scale = 1.0;
          bool state_is_finite = true;
          for (unsigned int i = 0; i < local_dof_indices.size(); ++i)
          {
            const double current_state = lin_solution[local_dof_indices[i]];
            const double cached_state = cached_cell->state[i];
            if (!std::isfinite(current_state) || !std::isfinite(cached_state))
            {
              state_is_finite = false;
              break;
            }
            max_state_change =
                std::max(max_state_change,
                         std::abs(current_state - cached_state));
            max_state_scale =
                std::max({max_state_scale,
                          std::abs(current_state),
                          std::abs(cached_state)});
          }
          if (state_is_finite &&
              max_state_change <= incrementalAssemblyTolerance *
                                      max_state_scale)
          {
            ++locally_reused_cells;
            continue;
          }
        }

        ++locally_assembled_cells;
        cell_matrix = 0;
        cell_rhs = 0;

        fe_values.reinit(cell);
        //         fes_values.reinit(cells);

        const double w_e = std::clamp(
            std::exp2(0.02 * (static_cast<double>(cell->level()) - 6)),
            0.9,
            1.1);

        const bool cell_uses_newton = cell->level() > linLevel;
        fe_values.get_function_values(old_solution, old_sv);
        fe_values.get_function_gradients(old_solution, old_sg);
        fe_values.get_function_values(lin_solution, lin_sv);
        fe_values.get_function_gradients(lin_solution, lin_sg);
        for (int i = 0; i <= mhdeq->DIRK.stage; i++)
        {
          fe_values.get_function_values(DIRK[i], *(pVecVec[2 + i]));
          fe_values.get_function_gradients(DIRK[i], *(pVecTen[2 + i]));
        }

        mhdeq->useNRLinearization(cell_uses_newton);
        std::array<double, Ne> weighted_rhs_terms;
        for (unsigned int q_point = 0; q_point < n_q_points; ++q_point)
        {
          mhdeq->set_state_vector_for_qp(pVecVec,
                                         pVecTen,
                                         q_point,
                                         estimate_dt);
          mhdeq->setFEvals(fe_values, q_point);
          mhdeq->calucate_matrix_rhs(operator_matrixes, cell_rhs_lin);

          // Stiffen the j = curl B rows where |j|/rho is significant (frozen
          // at the old time level, so this does not feed back).
          std::array<double, Ne> qp_weights;
          std::copy(weights, weights + Ne, qp_weights.begin());
          if (jEtaBoost > 1.0 && jEtaReference > 0.0)
          {
            const double boost =
                1.0 + (jEtaBoost - 1.0) *
                          std::min(1.0, mhdeq->getJOverRho() / jEtaReference);
            for (unsigned int m = 8; m <= 10; ++m)
              qp_weights[m] *= boost;
          }

          const double weighted_JxW = fe_values.JxW(q_point) * w_e;
          for (unsigned int m = 0; m < Ne; ++m)
            weighted_rhs_terms[m] =
                cell_rhs_lin(m) * qp_weights[m] * weighted_JxW;

          for (unsigned int i = 0; i < dofs_per_cell; ++i)
          {
            const unsigned int ci = comp[i];
            for (unsigned int m = 0; m < Ne; ++m)
              weighted_operator_values[i][m] =
                  operator_matrixes[i](m, ci) * qp_weights[m];
          }

          for (unsigned int i = 0; i < dofs_per_cell; i++)
          {
            const unsigned int ci = comp[i];
            double rhs_contribution = 0.0;
            for (unsigned int l = 0; l < Ne; ++l)
              rhs_contribution +=
                  operator_matrixes[i](l, ci) * weighted_rhs_terms[l];
            cell_rhs(i) += rhs_contribution;

            for (unsigned int j = i; j < dofs_per_cell; j++)
            {
              const unsigned int cj = comp[j];
              double matrix_contribution = 0.0;
              for (unsigned int m = 0; m < Ne; m++)
                matrix_contribution +=
                    weighted_operator_values[i][m] *
                    operator_matrixes[j](m, cj);
              matrix_contribution *= weighted_JxW;
              cell_matrix(i, j) += matrix_contribution;
              if (i != j)
                cell_matrix(j, i) += matrix_contribution;
            }
          }
        }

        for (unsigned int face_number = 0; face_number < GeometryInfo<dim>::faces_per_cell; ++face_number)
        {
          if (!cell->face(face_number)->at_boundary())
            continue;

          const types::boundary_id boundary_id =
              cell->face(face_number)->boundary_id();
          AssertThrow(boundary_id < boundary_conditions.size(),
                      ExcMessage("Boundary face has an unrecognized boundary id"));
          fe_face_values.reinit(cell, face_number);
          if (boundary_conditions[boundary_id]->needs_state_values())
            fe_face_values.get_function_values(lin_solution,
                                               face_state_values);
          const BoundaryAssemblyData<dim> boundary_data{
              fe_face_values,
              face_state_values,
              comp,
              cell->face(face_number)->measure(),
              static_cast<unsigned int>(fe.degree),
              weights[11],
              current_time,
              boxP1,
              boxP2};
          boundary_conditions[boundary_id]->assemble(boundary_data,
                                                     cell_matrix,
                                                     cell_rhs);
        }

        if (cached_cell != nullptr)
        {
          cached_cell->matrix *= -1.0;
          cached_cell->rhs *= -1.0;
          constraints.distribute_local_to_global(cached_cell->matrix,
                                                 cached_cell->rhs,
                                                 cached_cell->dof_indices,
                                                 system_matrix,
                                                 system_rhs);
        }

        constraints.distribute_local_to_global(cell_matrix,
                                               cell_rhs,
                                               local_dof_indices,
                                               system_matrix,
                                               system_rhs);

        if (incrementalAssembly)
        {
          CellAssemblyCache &cache =
              cached_cell == nullptr ? cellAssemblyCache[cell->id()]
                                     : *cached_cell;
          cache.dof_indices = local_dof_indices;
          cache.matrix = cell_matrix;
          cache.rhs = cell_rhs;
          cache.state.resize(local_dof_indices.size());
          for (unsigned int i = 0; i < local_dof_indices.size(); ++i)
            cache.state[i] = lin_solution[local_dof_indices[i]];
        }
      } // end of cell loop

    // TODO: using numerical flux instead of constraints - tutorial 33

    system_matrix.compress(VectorOperation::add);
    system_rhs.compress(VectorOperation::add);
    if (incrementalAssembly)
    {
      cellAssemblyCacheValid = true;
      const unsigned int local_counts[2] = {locally_reused_cells,
                                             locally_assembled_cells};
      unsigned int global_counts[2];
      Utilities::MPI::sum(local_counts,
                          mpi_communicator,
                          global_counts);
      lastReusedCellContributions = global_counts[0];
      lastAssembledCellContributions = global_counts[1];
      reusedCellContributionsThisStep += global_counts[0];
      assembledCellContributionsThisStep += global_counts[1];
    }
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
  void MHDProblem<dim>::run_rosenbrock()
  {
    if constexpr (dim != 2)
      throw std::invalid_argument("Rosenbrock-W2 currently supports only 2D.");
    else
    {
      parameters.prm.enter_subsection("Simulation");
      const int eta_method = parameters.prm.get_integer("eta method");
      const double eta_coefficient = parameters.prm.get_double("eta param 1");
      const double eta_threshold = parameters.prm.get_double("eta param 2");
      parameters.prm.leave_subsection();
      if (eta_method == 1)
        throw std::invalid_argument(
            "Rosenbrock-W2 does not yet support current-density resistivity.");
      const bool track_cap = eta_method == 2;
      const double cap = track_cap ? eta_threshold + 0.1 / eta_coefficient : 0.0;
      if (track_cap &&
          (!std::isfinite(eta_coefficient) || eta_coefficient <= 0.0 ||
           !std::isfinite(eta_threshold) || eta_threshold < 0.0 ||
           !std::isfinite(cap) || cap <= eta_threshold))
        throw std::invalid_argument("Invalid Rosenbrock-W2 drift resistivity parameters.");
      if (FEO != 1 || initRefin != 0 || checkpointSavePeriod != 0.0 ||
          !startStateFile.empty() || incrementalAssembly)
        throw std::invalid_argument(
            "Rosenbrock-W2 requires Q1, no initial refinement, checkpoints, restart or incremental assembly.");
      if (CGMmaxIt <= 0 || !std::isfinite(CGMprec) || CGMprec <= 0.0 ||
          !std::isfinite(totalTime) || !std::isfinite(outputFreq))
        throw std::invalid_argument("Invalid Rosenbrock-W2 solver or time settings.");
      for (const double value : {rosenbrockMaxDt, rosenbrockReferenceDt,
                                 rosenbrockRelativeTolerance,
                                 rosenbrockAbsoluteTolerance,
                                 rosenbrockConstraintTolerance})
        if (!std::isfinite(value) || value <= 0.0)
          throw std::invalid_argument("Rosenbrock-W2 timesteps and tolerances must be finite and positive.");

      std::vector<unsigned int> repetitions(dim);
      double lengths[dim];
      for (unsigned int d = 0; d < dim; ++d)
      {
        lengths[d] = boxP2[d] - boxP1[d];
        if (!std::isfinite(lengths[d]) || lengths[d] <= 0.0)
          throw std::invalid_argument("Rosenbrock-W2 requires a valid simulation box.");
      }
      const double minimum_length = *std::min_element(lengths, lengths + dim);
      for (unsigned int d = 0; d < dim; ++d)
        repetitions[d] = std::max(1U, static_cast<unsigned int>(
            lengths[d] / minimum_length + 0.5));
      GridGenerator::subdivided_hyper_rectangle(
          triangulation, repetitions, boxP1, boxP2, true);
      triangulation.refine_global(initSplit);
      mhdeq->setMinh(GridTools::minimal_cell_diameter(triangulation) / FEO);
      setup_system();
      project_initial_conditions();

      FESystem<2> lifted_fe(FE_Q<2>(1), Nv + Nt);
      DoFHandler<2> lifted_dofs(triangulation);
      lifted_dofs.distribute_dofs(lifted_fe);
      LiftedMHDOperator2D lifted(lifted_dofs, parameters, rosenbrockReferenceDt);
      const IndexSet lifted_owned = lifted_dofs.locally_owned_dofs();
      IndexSet lifted_relevant;
      DoFTools::extract_locally_relevant_dofs(lifted_dofs, lifted_relevant);
      RosenbrockVector state(lifted_owned, mpi_communicator),
          ghosted_state(lifted_owned, lifted_relevant, mpi_communicator),
          full(lifted_owned, mpi_communicator), half(lifted_owned, mpi_communicator),
          fine(lifted_owned, mpi_communicator), stage(lifted_owned, mpi_communicator),
          residual(lifted_owned, mpi_communicator);
      std::vector<types::global_dof_index> physical_indices(fe.n_dofs_per_cell()),
          lifted_indices(lifted_fe.n_dofs_per_cell());
      const auto transfer = [&](const bool to_lifted) {
        if (!to_lifted)
        {
          distributed_solution = 0.0;
          ghosted_state = state;
        }
        auto physical_cell = dof_handler.begin_active();
        auto lifted_cell = lifted_dofs.begin_active();
        for (; physical_cell != dof_handler.end(); ++physical_cell, ++lifted_cell)
          if (physical_cell->is_locally_owned())
          {
            physical_cell->get_dof_indices(physical_indices);
            lifted_cell->get_dof_indices(lifted_indices);
            for (unsigned int i = 0; i < fe.n_dofs_per_cell(); ++i)
            {
              const auto component = fe.system_to_component_index(i);
              const auto lifted_local = lifted_fe.component_to_system_index(
                  component.first, component.second);
              const auto physical_index = physical_indices[i];
              const auto lifted_index = lifted_indices[lifted_local];
              if (to_lifted && lifted_owned.is_element(lifted_index))
                state[lifted_index] = solution[physical_index];
              else if (!to_lifted && locally_owned_dofs.is_element(physical_index))
                distributed_solution[physical_index] = ghosted_state[lifted_index];
            }
          }
        if (to_lifted)
          state.compress(VectorOperation::insert);
        else
        {
          distributed_solution.compress(VectorOperation::insert);
          solution = distributed_solution;
        }
      };
      transfer(true);
      lifted.initialize_algebraic(state, 60, 0.1 * rosenbrockConstraintTolerance);
      transfer(false);
      unsigned int output_counter = 0, accepted = 0, rejected = 0, cap_events = 0;
      double time = 0.0, timestep = rosenbrockMaxDt, last_output = 0.0;
      output_results(output_counter++, time);
      RosenbrockMatrix jacobian, mass, stage_matrix;
      lifted.reinit_matrix(jacobian);
      lifted.reinit_matrix(mass);
      lifted.reinit_matrix(stage_matrix);
      const double event_tolerance = std::max(
          128.0 * std::numeric_limits<double>::epsilon() *
              std::max(1.0, std::abs(cap)),
          1e-9);
      std::vector<double> previous_drift;
      std::vector<LiftedCapSide> pending_sides;
      if (track_cap)
      {
        previous_drift = lifted.drift_samples(state);
        pending_sides.resize(previous_drift.size(), LiftedCapSide::automatic);
        bool on_switch = false;
        for (const double value : previous_drift)
          on_switch = on_switch || std::abs(value - cap) <= event_tolerance ||
                      std::abs(value - eta_threshold) <= event_tolerance;
        if (Utilities::MPI::max(on_switch ? 1U : 0U, mpi_communicator) != 0)
          throw std::runtime_error(
              "Rosenbrock-W2 initial state is too close to a resistivity switch.");
      }
      const auto global_any = [&](const bool local) {
        return Utilities::MPI::max(local ? 1U : 0U, mpi_communicator) != 0;
      };
      const auto take_step = [&](const RosenbrockVector &input, const double h,
                                 RosenbrockVector &output,
                                 const std::vector<LiftedCapSide> *sides) {
        lifted.evaluate(input, residual, &jacobian, &mass, sides, event_tolerance);
        stage_matrix.copy_from(mass);
        stage_matrix.add(-rosenbrock_w2_gamma() * h, jacobian);
        rosenbrock_w2_step(
            input, h, jacobian, stage_matrix,
            [&](const RosenbrockVector &x, RosenbrockVector &f) {
              lifted.evaluate(x, f);
            },
            CGMmaxIt, CGMprec, std::min(1e-10, rosenbrockRelativeTolerance * 0.01),
            stage, output);
        lifted.evaluate(stage, residual);
        const double stage_defect = lifted.algebraic_residual_norm(residual);
        lifted.evaluate(output, residual);
        return std::max(stage_defect, lifted.algebraic_residual_norm(residual));
      };
      while (time < totalTime)
      {
        double h = std::min(timestep, totalTime - time);
        if (!(h > 0.0) || time + h == time)
          throw std::runtime_error("Rosenbrock-W2 timestep cannot advance time.");
        double ratio = std::numeric_limits<double>::infinity();
        std::vector<LiftedCapSide> localized_sides(
            pending_sides.size(), LiftedCapSide::automatic);
        std::vector<double> fine_drift;
        bool localized = false, unresolved_crossing = false;
        try
        {
          const auto *restart_sides = track_cap ? &pending_sides : nullptr;
          double defect = take_step(state, h, full, restart_sides);
          std::vector<double> full_stage_drift, full_drift, half_stage_drift,
              half_drift, fine_stage_drift;
          if (track_cap)
          {
            full_stage_drift = lifted.drift_samples(stage);
            full_drift = lifted.drift_samples(full);
          }
          defect = std::max(
              defect, take_step(state, 0.5 * h, half, restart_sides));
          if (track_cap)
          {
            half_stage_drift = lifted.drift_samples(stage);
            half_drift = lifted.drift_samples(half);
          }
          defect = std::max(defect, take_step(half, 0.5 * h, fine, nullptr));
          if (track_cap)
          {
            fine_stage_drift = lifted.drift_samples(stage);
            fine_drift = lifted.drift_samples(fine);

            bool activation_crossing = false;
            bool cap_endpoint_crossing = false, cap_hidden_crossing = false;
            for (std::size_t i = 0; i < fine_drift.size(); ++i)
            {
              const double path[] = {
                  previous_drift[i], full_stage_drift[i], full_drift[i],
                  previous_drift[i], half_stage_drift[i], half_drift[i],
                  fine_stage_drift[i], fine_drift[i]};
              for (unsigned int p = 0; p + 1 < 8; ++p)
                if (p != 2 &&
                    (path[p] - eta_threshold) * (path[p + 1] - eta_threshold) < 0.0)
                  activation_crossing = true;
              if (pending_sides[i] != LiftedCapSide::automatic)
                continue;
              const bool sample_endpoint_crossing =
                  (previous_drift[i] - cap) * (fine_drift[i] - cap) < 0.0;
              cap_endpoint_crossing =
                  cap_endpoint_crossing || sample_endpoint_crossing;
              if (!sample_endpoint_crossing)
                for (unsigned int p = 0; p + 1 < 8; ++p)
                  if (p != 2 &&
                      (path[p] - cap) * (path[p + 1] - cap) < 0.0)
                    cap_hidden_crossing = true;
            }
            if (global_any(activation_crossing))
              throw std::runtime_error(
                  "Rosenbrock-W2 cannot yet handle resistivity activation crossings.");
            const bool global_endpoint_crossing = global_any(cap_endpoint_crossing);
            const bool global_hidden_crossing = global_any(cap_hidden_crossing);
            if (global_endpoint_crossing && !global_hidden_crossing)
            {
              double lo = 0.0, hi = h;
              for (unsigned int iteration = 0; iteration < 40; ++iteration)
              {
                const double midpoint = 0.5 * (lo + hi);
                RosenbrockVector midpoint_half(lifted_owned, mpi_communicator),
                    midpoint_fine(lifted_owned, mpi_communicator);
                take_step(state, 0.5 * midpoint, midpoint_half, restart_sides);
                take_step(midpoint_half, 0.5 * midpoint, midpoint_fine, nullptr);
                const auto midpoint_drift = lifted.drift_samples(midpoint_fine);
                bool crossed = false;
                for (std::size_t i = 0; i < midpoint_drift.size(); ++i)
                  if (pending_sides[i] == LiftedCapSide::automatic &&
                      (previous_drift[i] - cap) * (midpoint_drift[i] - cap) <= 0.0 &&
                      previous_drift[i] != cap)
                    crossed = true;
                if (global_any(crossed))
                  hi = midpoint;
                else
                  lo = midpoint;
              }
              h = hi;
              if (!(h > 0.0) || time + h == time)
                throw std::runtime_error("Rosenbrock-W2 cap event cannot advance time.");
              defect = take_step(state, h, full, restart_sides);
              defect = std::max(
                  defect, take_step(state, 0.5 * h, half, restart_sides));
              defect = std::max(defect, take_step(half, 0.5 * h, fine, nullptr));
              full_stage_drift = lifted.drift_samples(stage);
              full_drift = lifted.drift_samples(full);
              half_stage_drift = lifted.drift_samples(stage);
              half_drift = lifted.drift_samples(half);
              fine_stage_drift = lifted.drift_samples(stage);
              fine_drift = lifted.drift_samples(fine);
              bool local_event = false;
              for (std::size_t i = 0; i < fine_drift.size(); ++i)
                if (pending_sides[i] == LiftedCapSide::automatic &&
                    std::abs(fine_drift[i] - cap) <= event_tolerance &&
                    std::abs(previous_drift[i] - cap) > event_tolerance)
                {
                  localized_sides[i] = previous_drift[i] < cap ?
                      LiftedCapSide::capped : LiftedCapSide::active;
                  local_event = true;
                }
              localized = global_any(local_event);
              if (!localized)
                throw std::runtime_error("Rosenbrock-W2 could not localize cap event.");
            }
            else if (global_hidden_crossing)
              unresolved_crossing = true;
          }
          double local_error = 0.0;
          for (const auto i : lifted_owned)
          {
            const double scale = rosenbrockAbsoluteTolerance +
                rosenbrockRelativeTolerance * std::max(std::abs(state[i]),
                                                        std::abs(fine[i]));
            local_error = std::max(local_error, std::abs(fine[i] - full[i]) / scale);
          }
          ratio = std::max(Utilities::MPI::max(local_error, mpi_communicator),
                           defect / rosenbrockConstraintTolerance);
          if (track_cap)
          {
            double event_error = 0.0;
            for (std::size_t i = 0; i < fine_drift.size(); ++i)
              if (localized_sides[i] != LiftedCapSide::automatic)
                event_error = std::max(
                    event_error, std::abs(fine_drift[i] - cap) / event_tolerance);
            ratio = std::max(
                ratio, Utilities::MPI::max(event_error, mpi_communicator));
            if (global_any(unresolved_crossing))
              ratio = std::max(ratio, 2.0);
          }
          if (!std::isfinite(ratio))
            throw std::runtime_error("Non-finite Rosenbrock-W2 error estimate.");
        }
        catch (const InvalidLiftedMHDState &)
        {
          ratio = std::numeric_limits<double>::infinity();
        }
        if (ratio <= 1.0)
        {
          state = fine;
          if (track_cap)
          {
            previous_drift = std::move(fine_drift);
            for (std::size_t i = 0; i < pending_sides.size(); ++i)
              if (localized_sides[i] != LiftedCapSide::automatic)
                pending_sides[i] = localized_sides[i];
              else if (pending_sides[i] != LiftedCapSide::automatic &&
                       std::abs(previous_drift[i] - cap) > event_tolerance)
                pending_sides[i] = LiftedCapSide::automatic;
            if (localized)
            {
              ++cap_events;
              pcout << "Rosenbrock-W2 cap event at time " << time + h << std::endl;
            }
          }
          time += h;
          ++accepted;
          if (outputFreq == 0.0 || time >= output_counter * outputFreq ||
              time >= totalTime)
          {
            transfer(false);
            output_results(output_counter++, time);
            last_output = time;
          }
        }
        else
          ++rejected;
        const double factor = std::isfinite(ratio)
            ? (ratio > 0.0 ? std::clamp(0.8 * std::pow(ratio, -1.0 / 3.0),
                                       0.2, 2.0) : 2.0)
            : 0.5;
        timestep = std::min(rosenbrockMaxDt, h * factor);
      }
      if (last_output != time)
      {
        transfer(false);
        output_results(output_counter++, time);
      }
      pcout << "Rosenbrock-W2 time=" << time << " accepted=" << accepted
            << " rejected=" << rejected
            << (track_cap ? " cap_events=" + std::to_string(cap_events) : "")
            << std::endl;
    }
  }

  template <int dim>
  void MHDProblem<dim>::run()
  {
    if (intMethod == 6)
    {
      run_rosenbrock();
      return;
    }
    unsigned int sitr, output_counter = 0;
    unsigned int time_step = 0;
    unsigned int iter /*,linReset*/;
    //     double lastErr,err;
    // bool overflow=false;
    double sz[dim];
    std::vector<unsigned int> rep(dim);

    pcout << "Initial mesh refinement..." << std::endl;
    for (unsigned int i = 0; i < dim; i++)
      sz[i] = std::fabs(boxP1[i] - boxP2[i]);

    const double minSiz = *std::min_element(sz, sz + dim);
    // Match subdivisions to the shortest box dimension for near-cubic cells.
    for (unsigned int i = 0; i < dim; i++)
      rep[i] = std::max(
          1u, static_cast<unsigned int>(sz[i] / minSiz + 0.5));

    GridGenerator::subdivided_hyper_rectangle(triangulation, rep, boxP1, boxP2, true); // set box and colorize boundaries
    bool resume = false;
    if (!startStateFile.empty())
    {
      const std::string metadata = startStateFile + ".metadata";
      if (std::filesystem::exists(metadata))
      {
        triangulation.load(startStateFile + ".mesh");
        resume = true;
      }
      else
      {
        pcout << "Start state checkpoint not found: " << startStateFile
              << ". Starting from time zero." << std::endl;
      }
    }
    if (!resume)
      triangulation.refine_global(initSplit);
    mhdeq->setMinh(GridTools::minimal_cell_diameter(triangulation) / FEO);
    setup_system();
    if (resume)
      resume = load_state();
    pcout << "   initial mesh, ndofs: " << dof_handler.n_dofs() << std::endl;

    if (!resume)
    {
      auto last_n_dofs = dof_handler.n_dofs();
      pcout << "Refine gradients in initial conditions..." << std::endl;
      for (unsigned int i = 0; i < initRefin; i++)
      { // 5
        project_initial_conditions();
        setShockSmoothCoef();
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
      corrections();
      mhdeq->setNewDt();

      pcout << "   First output." << std::endl;
      old_solution = solution;
      setShockSmoothCoef();
      output_results(output_counter++, 0.0);
    }
    else
    {
      time_step = restoredTimeStep;
      output_counter = restoredOutputCounter;
      lin_solution = old_solution;
    }
    double time = resume ? restoredTime : 0.0;
    double next_checkpoint_time =
        checkpointSavePeriod > 0.0
            ? (std::floor(time / checkpointSavePeriod) + 1.0) *
                  checkpointSavePeriod
            : std::numeric_limits<double>::infinity();
    for (; time < totalTime;)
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
      current_time = time;
      (this->*timeStepInt)(iter, sitr);

      // mhdeq->checkDt(solution);
      if (time_step % 1 == 0)
      {
        pcout << "l. it.: " << iter << " s. it.:" << sitr
              << " dt=" << mhdeq->getDt()
              << " vmax=" << mhdeq->getVmax()
              << " Etamax=" << mhdeq->getEtaMax()
              << " lin update=" << lastLinearizationUpdate;
        if (incrementalAssembly)
          pcout << " reused cells=" << reusedCellContributionsThisStep << "/"
                << (reusedCellContributionsThisStep +
                    assembledCellContributionsThisStep);
        pcout << std::endl;
      }

      if (output_counter * outputFreq <= time)
      {
        pcout << output_counter << ". output" << std::endl;
        // setShockSmoothCoef(); // set refinement coeficients
        output_results(output_counter++, time);
      }

      time_step++;
      time += mhdeq->getDt();
      current_time = time;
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
        */
        pcout << "   refinement, ndofs: " << dof_handler.n_dofs() << std::endl;
        old_solution = solution;
        if (checkpointSavePeriod > 0.0 && time >= next_checkpoint_time)
        {
          save_state(time, time_step, output_counter);
          do
            next_checkpoint_time += checkpointSavePeriod;
          while (time >= next_checkpoint_time);
        }
        continue;
      }

      old_solution = solution;
      if (checkpointSavePeriod > 0.0 && time >= next_checkpoint_time)
      {
        save_state(time, time_step, output_counter);
        do
          next_checkpoint_time += checkpointSavePeriod;
        while (time >= next_checkpoint_time);
      }
    }
  }

  template <int dim>
  void MHDProblem<dim>::thetaMethod(unsigned int &iter, unsigned int &sitr)
  {
    mhdeq->resetDtEstimate();
    lin_solution = old_solution;
    iter = sitr = 0;
    reusedCellContributionsThisStep = 0;
    assembledCellContributionsThisStep = 0;
    for (;;)
    { // linearization
      assemble_system(iter == 0, incrementalAssembly && iter > 0);
      sitr += solve();
      corrections();
      residue = lin_solution;
      residue -= distributed_solution;
      double err = residue.linfty_norm(); // norm_sqr();

      lastLinearizationUpdate = err;
      iter++;
      if (err < linPrec)
      {
        if (incrementalAssembly && incrementalAssemblyTolerance > 0.0 &&
            lastReusedCellContributions > 0)
        {
          lin_solution = solution;
          assemble_system(false, false);
          sitr += solve();
          corrections();
          residue = lin_solution;
          residue -= distributed_solution;
          err = residue.linfty_norm();
          lastLinearizationUpdate = err;
          ++iter;
          if (err >= linPrec)
          {
            if (iter >= linmaxIt)
              break;
            solution.swap(lin_solution);
            continue;
          }
        }
        break; // linfty_norm  || (sitr - lastSitr) < 3
      }
      if (iter >= linmaxIt)
        break;
      solution.swap(lin_solution);
    }
  }

  template <int dim>
  void MHDProblem<dim>::DIRKmethod(unsigned int &iter, unsigned int &sitr)
  {
    const double step_time = current_time;
    mhdeq->resetDtEstimate();
    lin_solution = old_solution;
    iter = sitr = 0;
    lastLinearizationUpdate = 0.0;
    reusedCellContributionsThisStep = 0;
    assembledCellContributionsThisStep = 0;
    for (int i = 0; i < mhdeq->DIRK.maxStage; i++)
    {
      mhdeq->setDIRKStage(i);
      current_time = step_time + mhdeq->DIRK.tau[mhdeq->DIRK.method][i] *
                                     mhdeq->getDt();
      bool first_iteration_in_stage = true;
      unsigned int stage_iter = 0;
      double stage_update = 0.0;
      for (;;)
      { // linearization
        assemble_system(first_iteration_in_stage,
                        incrementalAssembly && !first_iteration_in_stage);
        first_iteration_in_stage = false;
        sitr += solve();
        corrections();
        residue = lin_solution;
        residue -= distributed_solution;
        double err = residue.linfty_norm(); // norm_sqr();
        AssertThrow(std::isfinite(err),
                    ExcMessage("Non-finite DIRK linearization update."));
        stage_update = err;
        iter++;
        ++stage_iter;
        if (err < linPrec)
        {
          if (incrementalAssembly && incrementalAssemblyTolerance > 0.0 &&
              lastReusedCellContributions > 0)
          {
            lin_solution = solution;
            assemble_system(false, false);
            sitr += solve();
            corrections();
            residue = lin_solution;
            residue -= distributed_solution;
            err = residue.linfty_norm();
            AssertThrow(std::isfinite(err),
                        ExcMessage("Non-finite DIRK linearization update."));
            stage_update = err;
            ++iter;
            ++stage_iter;
            if (err >= linPrec)
            {
              if (stage_iter >= linmaxIt)
                break;
              solution.swap(lin_solution);
              continue;
            }
          }
          break; // linfty_norm  || (sitr - lastSitr) < 3
        }
        if (stage_iter >= linmaxIt)
          break;
        solution.swap(lin_solution);
      }
      lastLinearizationUpdate = std::max(lastLinearizationUpdate, stage_update);
      if (stage_update >= linPrec)
        pcout << "WARN: DIRK stage " << i + 1
              << " reached the linearization limit with update "
              << stage_update << std::endl;
      DIRK[i] = solution;
      lin_solution = solution;
    }
    bool stiffly_accurate = true;
    const int stages = mhdeq->DIRK.maxStage;
    for (int i = 0; i < stages; ++i)
      if (mhdeq->DIRK.ab[mhdeq->DIRK.method][stages][i] !=
          mhdeq->DIRK.ab[mhdeq->DIRK.method][stages-1][i])
        stiffly_accurate = false;
    if (!stiffly_accurate)
    {
      current_time = step_time + mhdeq->getDt();
      mhdeq->setDIRKStage(stages);
      assemble_system(true);
      sitr += solve();
      corrections();
    }
    current_time = step_time;
  }

  template <int dim>
  void MHDProblem<dim>::void_step() // perform one time step with dt=0
  {                                 // Calculate current density and clean div B
    old_solution = solution;
    lin_solution = old_solution;
    mhdeq->setDt(0.0);
    if (intMethod != 0)
      mhdeq->setDIRKStage(0);
    mhdeq->resetDtEstimate();
    assemble_system(true);
    solve();
    // mhdeq->checkOverflow(distributed_solution,old_solution);
    solution = distributed_solution;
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

    cellAssemblyCacheValid = false;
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
