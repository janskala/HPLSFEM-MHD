#ifndef _PARAMS_
#define _PARAMS_

#include <deal.II/base/parameter_handler.h>
#include <array>
#include <list>
#include <iostream>

namespace mhd
{
  
  using namespace dealii;
  
  class Params
  {
  public:
    Params(const int, char *const *);
    ~Params();
    
    ParameterHandler   prm;
    void setGravity(double*);
    void setWeights(double*);
    std::array<unsigned int, 6> getBoundaryTypes();
    int getDim();
    int getMinElementDegree();
    int getMaxElementDegree();

  private:
    void print_usage_message();
    void declare_parameters();
  };
  
}

#endif //_PARAMS_
