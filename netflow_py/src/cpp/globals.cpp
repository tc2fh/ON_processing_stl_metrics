// Definitions of the NetFlowV2 global state.
//
// Upstream defines these in main.cpp, which is not compiled into the Python
// module (it holds the command line entry point). The declarations below are
// copied from NetFlowV2/main.cpp so that every other upstream translation unit
// links unchanged.
#include <math.h>

int nseg, nnod, nnodbc, nnodfl, nsegfl, mxx, myy, mzz, nodsegm;
int nitmax1, nitmax, varyviscosity, phaseseparation;
int *segtyp, *segname, *bcnodname, *bcnod, *bctyp, *nodname, *nodtyp;
int *nodrank, *nodout, *nk, *ista, *iend;
int **nodnod, **nodseg, **segnodname;

float pi1 = atan(1.0) * 4.0;
float facfp, vplas, mcvcorr, alx, aly, alz, lb, maxl;
float constvisc, consthd, tol, qtol, hdtol, omega, optw, optlam;
float *diam, *q, *qinput, *hd, *hdinput, *bcprfl, *bchd, *lseg, *qold, *hdold, *cond, *segpress;
float *bifpar, *cpar, *viscpar, *segvar, *nodvar, *xsl0, *xsl1, *xsl2;
float *qq, *tau, *length_weight, *histogramdisplay, *histogramweight;
float **cnode;
double *nodpress;
