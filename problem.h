#ifndef _PROBLEM_
#define _PROBLEM_

#define USE_TIMER
#ifdef USE_TIMER
#include <deal.II/base/timer.h>
#endif

#include <deal.II/lac/generic_linear_algebra.h>
#include <deal.II/base/utilities.h>
#include <deal.II/base/conditional_ostream.h>
#include <deal.II/base/index_set.h>
#include <deal.II/distributed/tria.h>
#include <deal.II/distributed/grid_refinement.h>
#include <deal.II/distributed/solution_transfer.h>

#include <memory>
#include <array>
#include <map>

namespace LA
{
#if defined(DEAL_II_WITH_PETSC) && !defined(DEAL_II_PETSC_WITH_COMPLEX) && \
  !(defined(DEAL_II_WITH_TRILINOS) && defined(FORCE_USE_OF_TRILINOS))
  using namespace dealii::LinearAlgebraPETSc;
#  define USE_PETSC_LA
#elif defined(DEAL_II_WITH_TRILINOS)
  using namespace dealii::LinearAlgebraTrilinos;
#else
#  error DEAL_II_WITH_PETSC or DEAL_II_WITH_TRILINOS required
#endif
} // namespace LA

#include <deal.II/base/quadrature_lib.h>
#include <deal.II/base/function.h>
#include <deal.II/base/logstream.h>
#include <deal.II/lac/vector.h>
#include <deal.II/lac/full_matrix.h>
#include <deal.II/lac/solver_cg.h>
//#include <deal.II/lac/constraint_matrix.h>
#include <deal.II/lac/affine_constraints.h>
//#include <deal.II/lac/compressed_simple_sparsity_pattern.h>
#include <deal.II/lac/sparsity_tools.h>

//#include <deal.II/lac/petsc_parallel_sparse_matrix.h>
#include <deal.II/lac/petsc_sparse_matrix.h>
//#include <deal.II/lac/petsc_parallel_vector.h>
#include <deal.II/lac/petsc_vector.h>
#include <deal.II/lac/petsc_solver.h>
#include <deal.II/lac/petsc_precondition.h>
#include <deal.II/lac/trilinos_precondition.h>

#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/tria_accessor.h>
#include <deal.II/grid/tria_iterator.h>
#include <deal.II/grid/grid_tools.h>

#include <deal.II/dofs/dof_handler.h>
#include <deal.II/dofs/dof_accessor.h>
#include <deal.II/dofs/dof_tools.h>

#include <deal.II/numerics/vector_tools.h>
#include <deal.II/numerics/data_out.h>
#include <deal.II/numerics/error_estimator.h>

#include <deal.II/fe/fe_values.h>
#include <deal.II/fe/fe_system.h>  // vector-valued finite elements
#include <deal.II/fe/fe_q.h>       // Q1 elements - H1
#include <deal.II/fe/fe_dgq.h>     // Discontinuous elements 
#include <deal.II/fe/fe_nedelec.h> // Nedelec elements - Hcurl -- up to 7th order
//#include <deal.II/fe/fe_abf.h>     // Arnold-Boffi-Falk (ABF) elements - Hdiv -- only supports 2nd order!
#include <deal.II/fe/fe_raviart_thomas.h>  // Raviart-Thomas elements

#include "equations.h"
#include "boundary.h"
#include "initcon.h"
#include "params.h"

namespace mhd
{
  using namespace dealii;

  template <int dim>
  class MHDProblem
  {
  public:
    MHDProblem(Params&);
    ~MHDProblem();
    void run();

  private:
    void setup_parameters(Params&);
    void setup_system();
    void assemble_system(bool estimate_dt = false,
                         bool reuse_cell_contributions = false);
    void save_state(const double time,
                    const unsigned int time_step,
                    const unsigned int output_counter);
    bool load_state();
    
    
    unsigned int solve();
    void refine_grid_simple();
    void refine_grid_rule();
    void setShockSmoothCoef();
    void transfer_solution();
    void project_magnetic_field_after_transfer(LA::MPI::Vector&);
    void output_results(const unsigned int cycle, const double time);
    void project_initial_conditions();  // implemented in initcon.cc
    void project_init_cnd_vecpot();     // implemented in initcon.cc
    void corrections();
    void void_step();
    void run_rosenbrock();

    MPI_Comm             mpi_communicator;
    Params              &parameters;
    
    parallel::distributed::
      Triangulation<dim> triangulation;
    DoFHandler<dim>      dof_handler;
//     DoFHandler<dim>      dof_handler_s;
    
    int                  FEO;
    FESystem<dim>        fe;
//     FE_Q<dim>            fes;  // FE for single variable

     AffineConstraints<double> constraints;
    //ConstraintMatrix     constraints;
    
    std::vector<FullMatrix<double>>  operator_matrixes;
    std::array<std::unique_ptr<BoundaryCondition<dim>>, 6> boundary_conditions;
    std::vector<Vector<double>>      qp_state_values[5];
    std::vector<std::vector<Tensor<1,dim>>> qp_state_gradients[5];
    std::vector<Vector<double> >*  DIRKv;
    std::vector<std::vector<Tensor<1,dim> > >*  DIRKg;
    
    IndexSet             locally_owned_dofs;
    IndexSet             locally_relevant_dofs;
//     IndexSet             local_dofs;  // eta dofs
//     IndexSet             local_relevant_dofs;  // eta

    LA::MPI::SparseMatrix system_matrix;
    LA::MPI::SparseMatrix projection_matrix;  // TODO: only B

    LA::MPI::Vector*      DIRK;  // Diagonal Implicit Runge-Kutta y_1 ... y_4 (up to 4th stage)
    LA::MPI::Vector       solution;
    LA::MPI::Vector       old_solution;
    LA::MPI::Vector       lin_solution;
    LA::MPI::Vector       system_rhs;
    LA::MPI::Vector       residue;
    LA::MPI::Vector       distributed_solution; // for solver
    struct CellAssemblyCache
    {
      std::vector<types::global_dof_index> dof_indices;
      std::vector<double> state;
      FullMatrix<double> matrix;
      Vector<double> rhs;
    };
    std::map<CellId, CellAssemblyCache> cellAssemblyCache;
    bool cellAssemblyCacheValid = false;
    bool incrementalAssembly = false;
    double jEtaBoost = 1.0;      // max boost of the J least-squares weight
    double jEtaReference = 1e-5; // eta at which the boost saturates
    double incrementalAssemblyTolerance = 1e-8;
    double rosenbrockMaxDt = 0.0;
    double rosenbrockReferenceDt = 0.0;
    double rosenbrockRelativeTolerance = 0.0;
    double rosenbrockAbsoluteTolerance = 0.0;
    double rosenbrockConstraintTolerance = 0.0;
    unsigned int lastReusedCellContributions = 0;
    unsigned int lastAssembledCellContributions = 0;
    unsigned int reusedCellContributionsThisStep = 0;
    unsigned int assembledCellContributionsThisStep = 0;
//     LA::MPI::Vector       eta,eta_dist;
    Vector<float>         shockIndicator;
    //BlockVector<float>   shockWeights;
    Vector<float>         shockWeights;
    double                lastLinearizationUpdate = 0.0;
    
    void thetaMethod(unsigned int &, unsigned int &);
    void DIRKmethod(unsigned int &, unsigned int &);
    
    ConditionalOStream   pcout;
#ifdef USE_TIMER
    TimerOutput          computing_timer;
#endif   
    MHDequations<dim>*   mhdeq;
    InitialValues<dim>*  initial_values;
    Point<dim>           boxP1,boxP2;  // Box definition
    
    double totalTime;
    double current_time = 0.0;
    double outputFreq;
    int    outputFmt;
    double CGMprec;
    double linPrec;
    double checkpointSavePeriod;
    std::string startStateFile;
    double restoredTime = 0.0;
    double restoredDt = 1e-6;
    unsigned int restoredTimeStep = 0;
    unsigned int restoredOutputCounter = 0;
    int CGMmaxIt;
    unsigned int linmaxIt;
    int linLevel;
    
    unsigned int meshMinLev;
    unsigned int meshMaxLev;
    unsigned int meshLev;
    double meshRefGrad;
    double meshCoaGrad;
    unsigned int initSplit;
    unsigned int initRefin;
    unsigned int intMethod;
    unsigned int gausIntOrd;
    unsigned int initCond;
    typedef void (MHDProblem::*p2TimeStepInt)(unsigned int&, unsigned int&);
    p2TimeStepInt timeStepInt;
    
    //class Postprocessor;  // the derived quatities for output
  };
  
  //template class MHDProblem<1>;  // parallel version of deal does not support 1D
  template class MHDProblem<2>;  // create code for 1D to be able link it....
  template class MHDProblem<3>;
  
} // end of namespace mhd

#endif //_PROBLEM_
