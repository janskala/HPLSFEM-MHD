#include <iostream>
#include <cstdio>
#include <algorithm>
#include <cmath>
#include <limits>
#include <fstream>
#include <filesystem>
#include <cstdlib>
#include <iomanip>
#include <cerrno>

#include "problem.h"
#include "current_scaling.h"
#include "surrogate.h"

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
#ifndef USE_TIMER
    AssertThrow(std::getenv("HPLSFEM_SCALING_TIMING") == nullptr,
                ExcMessage("Scaling timing requires a build with HPLSFEM_ENABLE_TIMERS=ON."));
#endif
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
      AssertThrow(!pars.prm.get_bool("Incremental assembly"),
                  ExcMessage("Incremental assembly is available on the "
                             "experimental/incremental-assembly branch."));
      checkpointSavePeriod =
          pars.prm.get_double("Checkpoint save period");
      startStateFile =
          pars.prm.get("Start state");
      gausIntOrd = pars.prm.get_integer("Gauss int ord");
      intMethod = pars.prm.get_integer("Time integration");
      surrogateEnabled = pars.prm.get_bool("Large cell surrogate");
      currentScalingEnabled = pars.prm.get_bool("Current density scaling");
    }
    pars.prm.leave_subsection();
    if (surrogateEnabled)
      pcout << "Large cell surrogate: diagonal, h/h_min >= 16; "
               "work weight 1000, default constraint weight 250." << std::endl;
    if (currentScalingEnabled)
      pcout << "Current density scaling: J = (3000/dt) * J_scaled" << std::endl;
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
    if (currentScalingEnabled)
    {
      currentDofs.assign(locally_owned_dofs.n_elements(), 2);
      std::vector<types::global_dof_index> indices(fe.dofs_per_cell);
      for (const auto &cell : dof_handler.active_cell_iterators())
        if (!cell->is_artificial())
        {
          cell->get_dof_indices(indices);
          for (unsigned int i = 0; i < fe.dofs_per_cell; ++i)
            if (locally_owned_dofs.is_element(indices[i]))
              currentDofs[locally_owned_dofs.index_within_set(indices[i])] =
                  is_current_component(fe.system_to_component_index(i).first);
        }
      for (const auto current : currentDofs)
        AssertThrow(current != 2, ExcMessage("Could not map an owned DoF."));
    }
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
    AssertThrow(std::filesystem::exists(metadata),
                ExcMessage("Start state checkpoint not found: " + startStateFile));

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
  void MHDProblem<dim>::assemble_system(const bool estimate_dt)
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
    std::vector<std::array<double, Ne>> selected_operator_values(
        dofs_per_cell);
    std::vector<std::array<double, Ne>> weighted_operator_values(
        dofs_per_cell);
    for (unsigned int i = 0; i < dofs_per_cell; ++i)
      comp[i] = fe.system_to_component_index(i).first;

    const double scale = currentScalingEnabled ? current_scale(mhdeq->getDt()) : 1.0;
    system_matrix = 0.0;
    system_rhs = 0.0;

    // Now we can begin with the loop over all cells:
    typename DoFHandler<dim>::active_cell_iterator cell = dof_handler.begin_active(),
                                                   endc = dof_handler.end(); //,
                                                                             //                                                    cells = dof_handler_s.begin_active();
    for (; cell != endc; ++cell)
      if (cell->is_locally_owned())
      {
        cell->get_dof_indices(local_dof_indices);
        const bool eligible = surrogateIteration >= 0 &&
            cell->diameter() + 1e-12 * surrogateMinDiameter >=
                surrogateRatio * surrogateMinDiameter && !cell->at_boundary();
        if (eligible && surrogateIteration > 0)
        {
          auto entry = surrogateCache.find(cell->id());
          AssertThrow(entry != surrogateCache.end(),
                      ExcMessage("Missing first-iteration surrogate data."));
          auto &cached = entry->second;
          if (!cached.prepared)
          {
            Vector<double> anchor(dofs_per_cell);
            for (unsigned int i = 0; i < dofs_per_cell; ++i)
              anchor[i] = lin_solution[local_dof_indices[i]];
            make_diagonal_surrogate(cached.matrix, cached.rhs, anchor);
            cached.prepared = true;
          }
          if (scale != 1.0)
          {
            cell_matrix = cached.matrix;
            cell_rhs = cached.rhs;
            scale_local_system(cell_matrix, cell_rhs, comp, scale);
            constraints.distribute_local_to_global(cell_matrix, cell_rhs,
                                                   local_dof_indices,
                                                   system_matrix, system_rhs);
          }
          else
            constraints.distribute_local_to_global(cached.matrix, cached.rhs,
                                                   local_dof_indices,
                                                   system_matrix, system_rhs);
          continue;
        }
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
          mhdeq->calculate_selected_matrix_rhs(operator_matrixes, cell_rhs_lin, comp);

          const double weighted_JxW = fe_values.JxW(q_point) * w_e;
          for (unsigned int m = 0; m < Ne; ++m)
            weighted_rhs_terms[m] =
                cell_rhs_lin(m) * weights[m] * weighted_JxW;

          for (unsigned int i = 0; i < dofs_per_cell; ++i)
          {
            const unsigned int ci = comp[i];
            for (unsigned int m = 0; m < Ne; ++m)
            {
              selected_operator_values[i][m] = operator_matrixes[i](m, ci);
              weighted_operator_values[i][m] =
                  selected_operator_values[i][m] * weights[m];
            }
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
              double matrix_contribution = 0.0;
              for (unsigned int m = 0; m < Ne; m++)
                matrix_contribution +=
                    weighted_operator_values[i][m] *
                    selected_operator_values[j][m];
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

        if (eligible && surrogateIteration == 0)
        {
          auto &saved = surrogateCache[cell->id()];
          saved.matrix = cell_matrix;
          saved.rhs = cell_rhs;
        }
        if (scale != 1.0)
          scale_local_system(cell_matrix, cell_rhs, comp, scale);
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

    const double scale = currentScalingEnabled ? current_scale(mhdeq->getDt()) : 1.0;
    const auto scale_solution = [this, scale](const bool to_scaled) {
      for (const auto i : locally_owned_dofs)
        if (currentDofs[locally_owned_dofs.index_within_set(i)])
        {
          if (to_scaled)
            distributed_solution[i] /= scale;
          else
            distributed_solution[i] *= scale;
        }
      distributed_solution.compress(VectorOperation::insert);
    };
    if (scale != 1.0)
      scale_solution(true);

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
        LA::SolverGMRES::AdditionalData gmres_data;
        LA::SolverGMRES solver(solver_control, gmres_data);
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
        if (scale != 1.0)
          scale_solution(false);
        return solve();
      }
    default:
      throw std::runtime_error("Unknown solverMethod encountered");
    }

    if (scale != 1.0)
      scale_solution(false);
    AssertThrow(std::isfinite(distributed_solution.l2_norm()) &&
                    std::isfinite(solver_control.last_value()),
                ExcMessage("Linear solver produced a non-finite result."));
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
      AssertThrow(std::filesystem::exists(metadata),
                  ExcMessage("Start state checkpoint not found: " + startStateFile));
      triangulation.load(startStateFile + ".mesh");
      resume = true;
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
    boost::signals2::scoped_connection weight_connection;
    unsigned long penalty = surrogateEnabled ? 250 : 0;
    if (const char *weight_text = std::getenv("HPLSFEM_CONSTRAINT_WEIGHT"))
    {
      char *end = nullptr;
      errno = 0;
      penalty = std::strtoul(weight_text, &end, 10);
      AssertThrow(errno == 0 && end != weight_text && *end == '\0' &&
                      penalty > 0 && penalty <= 2000,
                  ExcMessage("Constraint partition weight must be between 1 and 2000."));
    }
    if (surrogateEnabled || penalty > 0)
    {
      weight_connection = triangulation.signals.weight.connect(
          [this, penalty](const typename dealii::Triangulation<dim>::cell_iterator &cell,
                          const CellStatus status) -> unsigned int {
            const auto constraint_count = [this](const auto &active_cell) {
              AssertThrow(active_cell->is_active() && !active_cell->is_artificial(),
                          ExcMessage("Constraint weight needs an accessible active cell."));
              std::vector<types::global_dof_index> indices(fe.dofs_per_cell);
              active_cell->as_dof_handler_iterator(dof_handler)->get_dof_indices(indices);
              unsigned int count = 0;
              for (const auto index : indices)
                count += constraints.is_constrained(index);
              return count;
            };
            unsigned int count = 0;
            bool refined = false;
            switch (status)
            {
              case CellStatus::cell_will_persist:
                count = constraint_count(cell);
                break;
              case CellStatus::cell_will_be_refined:
              case CellStatus::cell_invalid:
                refined = true;
                count = constraint_count(cell);
                break;
              case CellStatus::children_will_be_coarsened:
              {
                unsigned int children = 0;
                for (const auto &child : cell->child_iterators())
                  if (child->is_active() && !child->is_artificial())
                  {
                    count += constraint_count(child);
                    ++children;
                  }
                AssertThrow(children > 0,
                            ExcMessage("No accessible children for coarsening weight."));
                count = (count + children / 2) / children;
                break;
              }
              default:
                AssertThrow(false, ExcMessage("Unexpected cell status during weighting."));
            }
            bool full_work = false;
            if (surrogateEnabled)
            {
              AssertThrow(surrogateMinDiameter > 0.0,
                          ExcMessage("Missing previous mesh diameter for work weights."));
              const double future_diameter = cell->diameter() * (refined ? 0.5 : 1.0);
              full_work = cell->at_boundary() ||
                  future_diameter + 1e-12 * surrogateMinDiameter <
                      surrogateRatio * surrogateMinDiameter;
            }
            return 1000u + (full_work ? 1000u : 0u) +
                static_cast<unsigned int>((penalty * count + Nv / 2) / Nv);
          });
      pcout << "Constraint partition penalty: " << penalty << std::endl;
    }
    double time = resume ? restoredTime : 0.0;
    double next_checkpoint_time =
        checkpointSavePeriod > 0.0
            ? (std::floor(time / checkpointSavePeriod) + 1.0) *
                  checkpointSavePeriod
            : std::numeric_limits<double>::infinity();
#ifdef USE_TIMER
    const bool scaling_timing = std::getenv("HPLSFEM_SCALING_TIMING") != nullptr;
    std::map<std::string, double> timing_start;
    double integration_start = 0.0, refinement_time = 0.0;
    unsigned int integration_steps = 0, integration_outputs = 0, refinements = 0;
    types::global_cell_index initial_cells = 0;
    types::global_dof_index initial_dofs = 0;
    if (scaling_timing)
    {
      initial_cells = triangulation.n_global_active_cells();
      initial_dofs = dof_handler.n_dofs();
      timing_start = computing_timer.get_summary_data(TimerOutput::total_wall_time);
      MPI_Barrier(mpi_communicator);
      integration_start = MPI_Wtime();
    }
#endif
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
        pcout << std::endl;
      }

      if (output_counter * outputFreq <= time)
      {
        pcout << output_counter << ". output" << std::endl;
        // setShockSmoothCoef(); // set refinement coeficients
        output_results(output_counter++, time);
#ifdef USE_TIMER
        if (scaling_timing)
          ++integration_outputs;
#endif
      }

      time_step++;
#ifdef USE_TIMER
      if (scaling_timing)
        ++integration_steps;
#endif
      time += mhdeq->getDt();
      current_time = time;
      mhdeq->setNewDt();

      if (time_step % 5 == 0)
      {
#ifdef USE_TIMER
        const double refinement_start = scaling_timing ? MPI_Wtime() : 0.0;
#endif
        setShockSmoothCoef(); // set refinement coeficients
        refine_grid_rule();
#ifdef USE_TIMER
        if (scaling_timing)
        {
          refinement_time += MPI_Wtime() - refinement_start;
          ++refinements;
        }
#endif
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
#ifdef USE_TIMER
    if (scaling_timing)
    {
      const double integration_time = MPI_Wtime() - integration_start;
      const auto timing_end =
          computing_timer.get_summary_data(TimerOutput::total_wall_time);
      const auto elapsed = [&](const std::string &name) {
        const auto start = timing_start.find(name);
        const auto end = timing_end.find(name);
        return (end == timing_end.end() ? 0.0 : end->second) -
               (start == timing_start.end() ? 0.0 : start->second);
      };
      const double max_integration =
          Utilities::MPI::max(integration_time, mpi_communicator);
      const double max_assembly =
          Utilities::MPI::max(elapsed("assembly"), mpi_communicator);
      const double max_solve =
          Utilities::MPI::max(elapsed("solve"), mpi_communicator);
      const double max_refinement =
          Utilities::MPI::max(refinement_time, mpi_communicator);
      const double max_output =
          Utilities::MPI::max(elapsed("output"), mpi_communicator);
      pcout << std::setprecision(17)
            << "SCALING_TIMING"
            << " integration=" << max_integration
            << " assembly=" << max_assembly
            << " solver=" << max_solve
            << " refinement=" << max_refinement
            << " output=" << max_output
            << " steps=" << integration_steps
            << " outputs=" << integration_outputs
            << " refinements=" << refinements
            << " h5=" << (outputFmt == 1)
            << " initial_output=" << !resume
            << " initial_cells=" << initial_cells
            << " initial_dofs=" << initial_dofs
            << " final_cells=" << triangulation.n_global_active_cells()
            << " final_dofs=" << dof_handler.n_dofs()
            << " final_time=" << time << std::endl;
    }
#endif
  }

  template <int dim>
  void MHDProblem<dim>::thetaMethod(unsigned int &iter, unsigned int &sitr)
  {
    if (surrogateEnabled)
    {
      surrogateCache.clear();
      surrogateMinDiameter = GridTools::minimal_cell_diameter(triangulation);
    }
    mhdeq->resetDtEstimate();
    lin_solution = old_solution;
    iter = sitr = 0;
    for (;;)
    { // linearization
      if (surrogateEnabled)
        surrogateIteration = static_cast<int>(iter);
      assemble_system(iter == 0);
      sitr += solve();
      corrections();
      residue = lin_solution;
      residue -= distributed_solution;
      double err = residue.linfty_norm(); // norm_sqr();

      lastLinearizationUpdate = err;
      iter++;
      if (err < linPrec)
        break; // linfty_norm  || (sitr - lastSitr) < 3
      if (iter >= linmaxIt)
        break;
      solution.swap(lin_solution);
    }
    surrogateIteration = -1;
    if (currentScalingEnabled && !(lastLinearizationUpdate < linPrec))
      pcout << "WARN: nonlinear iteration limit reached at time " << current_time
            << " with update " << lastLinearizationUpdate << std::endl;
  }

  template <int dim>
  void MHDProblem<dim>::DIRKmethod(unsigned int &iter, unsigned int &sitr)
  {
    const double step_time = current_time;
    mhdeq->resetDtEstimate();
    lin_solution = old_solution;
    iter = sitr = 0;
    lastLinearizationUpdate = 0.0;
    if (surrogateEnabled)
      surrogateMinDiameter = GridTools::minimal_cell_diameter(triangulation);
    for (int i = 0; i < mhdeq->DIRK.maxStage; i++)
    {
      if (surrogateEnabled)
        surrogateCache.clear();
      mhdeq->setDIRKStage(i);
      current_time = step_time + mhdeq->DIRK.tau[mhdeq->DIRK.method][i] *
                                     mhdeq->getDt();
      bool first_iteration_in_stage = true;
      unsigned int stage_iter = 0;
      double stage_update = 0.0;
      for (;;)
      { // linearization
        if (surrogateEnabled)
          surrogateIteration = static_cast<int>(stage_iter);
        assemble_system(first_iteration_in_stage);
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
          break; // linfty_norm  || (sitr - lastSitr) < 3
        if (stage_iter >= linmaxIt)
          break;
        solution.swap(lin_solution);
      }
      if (currentScalingEnabled && !(stage_update < linPrec))
        pcout << "WARN: DIRK stage " << i << " nonlinear iteration limit reached at time "
              << current_time << " with update " << stage_update << std::endl;
      lastLinearizationUpdate = std::max(lastLinearizationUpdate, stage_update);
      DIRK[i] = solution;
      lin_solution = solution;
    }
    surrogateIteration = -1;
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
    // At dt=0, unconstrained current-density rows can be identically zero.
    // Preserve their transferred values instead of passing a singular
    // diagonal to the Jacobi preconditioner.
    {
      std::vector<types::global_dof_index> zero_rows;
      unsigned int invalid_row = 0;
      for (const auto i : locally_owned_dofs)
        if (system_matrix.diag_element(i) == 0.0)
        {
          zero_rows.push_back(i);
          invalid_row |= system_rhs[i] != 0.0;
          const auto row_end = system_matrix.end(i);
          for (auto entry = system_matrix.begin(i); entry != row_end; ++entry)
            invalid_row |= entry->value() != 0.0;
        }
      AssertThrow(Utilities::MPI::max(invalid_row, mpi_communicator) == 0,
                  ExcMessage("Zero diagonal in a nonzero cleaning-system row."));
      if (Utilities::MPI::sum(zero_rows.size(), mpi_communicator) != 0)
      {
        for (const auto i : zero_rows)
        {
          system_matrix.set(i, i, 1.0);
          system_rhs[i] = distributed_solution[i];
        }
        system_matrix.compress(VectorOperation::insert);
        system_rhs.compress(VectorOperation::insert);
      }
    }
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
