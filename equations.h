#ifndef _EQUATIONS_
#define _EQUATIONS_

#include <deal.II/fe/fe_values.h>
#include <deal.II/numerics/vector_tools.h>
#include <deal.II/numerics/matrix_tools.h>
#include <deal.II/lac/generic_linear_algebra.h>
#include "resistivity.h"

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

#include "params.h"

#define Ne  12   // Number of the equations  - MHD + div B
#define Nv  11   // Number of the variables
#define Nt  8    // Number of time dependent equations

namespace mhd
{
  using namespace dealii;
  
  typedef struct{  // mapping from dof to system component and vice versa
  std::vector<unsigned int> cmpInx;
  std::vector<unsigned int> dof;
  std::vector<std::array<unsigned int, Nv>> stateD; // stores dofs for state vector for operator
  unsigned int Ndofs;
  unsigned int Nstv;
  } mapDoFs;
  
  template <int dim>
  class MHDequations
  {
  public:
    MHDequations(Params&, MPI_Comm);
    ~MHDequations();
    
    struct{
      double ab[5][4][3];
      double tau[5][3];
      const unsigned int orders[5]={2,2,3,3,4};
      const unsigned int stages[5]={1,2,2,3,3};
      const unsigned int maxStageAll=3;
      int maxStage;
      int stage;
      int method;
    }DIRK;
    
    void setDIRKMethod(unsigned int);
    void setDIRKStage(unsigned int);
    void setThetaMethod();
    
    void dumpenOsc(const bool isMax, const bool isSteep);
    void set_state_vector_for_qp(std::vector<Vector<double> >**,
                        std::vector<std::vector<Tensor<1,dim> > >**,
                        const unsigned int,
                        const bool estimate_dt);
    void setFEvals(const FEValues<dim>&, const unsigned int);
    void setFEvals(const FEFaceValues<dim>&, const unsigned int);
    
    void calucate_matrix_rhs(std::vector<FullMatrix<double>>&, Vector<double>&);
    void calculate_selected_matrix_rhs(std::vector<FullMatrix<double>>&,
                                       Vector<double>&,
                                       const std::vector<unsigned int>&);
    void set_operators_full(std::vector<FullMatrix<double>>&);
    void set_operators_final(std::vector<FullMatrix<double>>&);
    void set_rhs_old(Vector<double>&);
    void set_rhs_theta(Vector<double>&);
    void set_rhs_DIRK(Vector<double>&);
    void set_rhs_DIRK_last(Vector<double>&);
    
    void JacobiM(const Vector<double>&);
    void dxA(const Vector<double>& v, const std::vector<Tensor<1,dim>>&);
//     void fluxes(double v[]);
//    bool checkOverflow(LA::MPI::Vector&, LA::MPI::Vector&);
//    void checkDt(LA::MPI::Vector&);
    void checkDt();
    void resetDtEstimate();
    void setNewDt();
    double* getWeights();
    double getDt();
    double getVma();
    double getEtaDt();
    void setMinh(double minh);
    void setDt(double);
    double getVmax();
    double getEta();
    double getEtaMax();
    double getEta(const Vector<double>& V)
    {
      return std::visit(
          [this, &V](const auto &model) { return model(V, ETAmax); },
          eta_model);
    }
    void useNRLinearization(bool);
    bool isFinalStage();
    
    void reinitFEval(const unsigned int);
    
    // RHS of MHD equations
    class RightHandSide :  public Function<dim>
    {
    public:
      RightHandSide();

      virtual void vector_value(const Point<dim> &p,
                                Vector<double>   &values) const override;

      virtual void vector_value_list(const std::vector<Point<dim> > &points,
                                      std::vector<Vector<double> >   &value_list) const override;
    };
    RightHandSide rhs;
    
  private:
    void set_operators_full_selected(std::vector<FullMatrix<double>>&,
                                     const std::vector<unsigned int>&);
    void set_operators_final_selected(std::vector<FullMatrix<double>>&,
                                      const std::vector<unsigned int>&);
    MPI_Comm            mpi_communicator;
    
    double               A[3][Ne][Nv]; // Jacobi matrix from fluxes Fx, Fy and Fz
    double               B[Ne][Nv];    // \sum_i dA_i/dx_i
    Vector<double>*      V[2+3];       // prev state vectors \Psi 0:(t-1), 1:(lin), 2..4:DIRK
    std::vector<Tensor<1,dim>> *   G[2+3];       // d\Psi/dx_i
    double               *fev[Nv],*feg[3][Nv];
    double weights[Ne]={1e4,1.0,1.0, 1.0,1.0,1.0, 1.0,1.0, 1e-0, 1e-0, 1e-0, 1e0};
    
    double        dt;                  // time step size
    double        newdt;
    double        theta=0.6;
    double        GAMMA=5.0/3.0;
    double        gravity[3];
    double        ETA,ETAg[3],ETAmax;
    ResistivityModel eta_model{ConstantResistivity{}};
    double        CFL=0.2;
    double        vmax;
    double        hmin;
    unsigned int  feval_size=Nv;
    
    bool          NRLin;               // Newton-Raphson linearization will be used
    bool          NRLinBck;            // Used in DIRK for backup NRLin in last part of DIRK
    bool          finalStage;
    
    typedef void (MHDequations::*r2clcMat)(std::vector<FullMatrix<double>>&);
    r2clcMat clcMat;
    typedef void (MHDequations::*p2clcRhs)(Vector<double>&);
    p2clcRhs clcRhs;
    
  };
  
  //template class MHDequations<1>;  // create code for 1D to be able link it....
  template class MHDequations<2>;
  template class MHDequations<3>;

} // end of namespace mhd

#endif //_EQUATIONS_
