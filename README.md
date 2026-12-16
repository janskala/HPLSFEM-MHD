# HPLSFEM-MHD
MHD solver based on the LS-FEM.

The DIRK methods use `Number of linearizations` as a per-stage limit. A
warning is printed if a stage reaches that limit without meeting the
linearization tolerance. For DIRK, the reported linearization update is the
largest final stage update, not a nonlinear residual. Resistivity remains
frozen at the old time level. Non-stiffly-accurate methods enforce the
current and divergence constraints during their final projection.

To run the DIRK regression test, configure with `-DHPLSFEM_BUILD_TESTS=ON`,
build the project, and run `ctest --output-on-failure -R dirk`.
