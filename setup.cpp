#include "idefix.hpp"
#include "setup.hpp"
#include "analysis.hpp"
#include <random>

real rInGlob;
real rOutGlob;
real thInGlob;
real thOutGlob;
real epsilonGlob;
real densityFloorGlob;
real A0Glob;
real NrGlob;
real NthGlob;
real ampGlob;
enum GravityPotential {Kepler, Einstein};
GravityPotential gravityGlob;
real tiltGlob;
real spinGlob;

Analysis *analysis;
void AnalysisFunction(DataBlock &data) {
    analysis->PerformAnalysis(data);
}

void MySoundSpeed(DataBlock &data, const real t, IdefixArray3D<real> &cs) {
    IdefixArray1D<real> r = data.x[IDIR];
    IdefixArray1D<real> th = data.x[JDIR];
    IdefixArray1D<real> phi = data.x[KDIR];
    real epsilon = epsilonGlob;

    idefix_for("MySoundSpeed",0,data.np_tot[KDIR],0,data.np_tot[JDIR],0,data.np_tot[IDIR],
                KOKKOS_LAMBDA (int k, int j, int i) {
                    cs(k,j,i) = epsilon / sqrt(r(i));       // No need to normalize as the hypothesis is epsilon*v_eq
                });
}

KOKKOS_INLINE_FUNCTION real computeVaMax(real t_change, real Va_max_init, real Va_max_final, real t){
    real Va_max;
    if (t < t_change) {
        Va_max = t * (Va_max_final - Va_max_init) / t_change + Va_max_init;
    }
    else {
        Va_max = Va_max_final;
    }

    return Va_max;
}

void InternalBoundary(Hydro *hydro, const real t) {
    auto *data = hydro->data;
    IdefixArray4D<real> Vc = hydro->Vc;
    real densityFloor = densityFloorGlob;
    real Va_max = computeVaMax(4.0, 50.0, 8.0, t);

    idefix_for("InternalBoundary",
                0, data->np_tot[KDIR],
                0, data->np_tot[JDIR],
                0, data->np_tot[IDIR],
                KOKKOS_LAMBDA (int k, int j, int i) {
                    real B = sqrt(pow(Vc(BX1,k,j,i), 2) + pow(Vc(BX2,k,j,i), 2) + pow(Vc(BX3,k,j,i), 2)) ;
                    real Va = B / sqrt(Vc(RHO,k,j,i));
                    if (pow(Va, 2) > pow(Va_max, 2)) {
                        Vc(RHO,k,j,i) = pow(B, 2) / pow(Va_max, 2);
                    }

                    if(Vc(RHO,k,j,i) < densityFloor) {
                        real px1 = Vc(VX1,k,j,i) * Vc(RHO,k,j,i);
                        real px2 = Vc(VX2,k,j,i) * Vc(RHO,k,j,i);
                        real px3 = Vc(VX3,k,j,i) * Vc(RHO,k,j,i);

                        Vc(RHO,k,j,i) = densityFloor;
                        Vc(VX1,k,j,i) = px1/densityFloor;
                        Vc(VX2,k,j,i) = px2/densityFloor;
                        Vc(VX3,k,j,i) = px3/densityFloor;
                    }
                });
}

void GravitomagneticTerm(Hydro *hydro, const real t, const real dtin) {
    auto *data = hydro->data;
    IdefixArray4D<real> Vc = hydro->Vc;
    IdefixArray4D<real> Uc = hydro->Uc;
    IdefixArray1D<real> x1 = data->x[IDIR];
    IdefixArray1D<real> x2 = data->x[JDIR];
    IdefixArray1D<real> x3 = data->x[KDIR];
    real dt = dtin;
    IdefixArray3D<real> InvDT = hydro->InvDt;

    real spin = spinGlob;
    real tilt = tiltGlob * M_PI / 180;
    // -tilt so that the initial precession is zero
    real Sx = spin * sin(-tilt);
    real Sy = ZERO_F;
    real Sz = spin * cos(-tilt);

    idefix_for("GravitomagneticTerm",
        0, data->np_tot[KDIR],
        0, data->np_tot[JDIR],
        0, data->np_tot[IDIR],
        KOKKOS_LAMBDA (int k, int j, int i) {
            real r = x1(i);
            real th = x2(j);
            real phi = x3(k);
            real Vr = Vc(VX1,k,j,i);
            real Vth = Vc(VX2,k,j,i);
            real Vphi = Vc(VX3,k,j,i);

            // Already normalized by r_g
            real Sr = sin(th)*cos(phi)*Sx + sin(th)*sin(phi)*Sy + cos(th)*Sz;
            real Sth = cos(th)*cos(phi)*Sx + cos(th)*sin(phi)*Sy - sin(th)*Sz;
            real Sphi = - sin(phi)*Sx + cos(phi)*Sy;
            real hr = -4*Sr / pow(r,3);
            real hth = 2*Sth / pow(r,3);
            real hphi = 2*Sphi / pow(r,3);
            real Vcrossh_r = Vth*hphi - Vphi*hth;
            real Vcrossh_th = Vphi*hr - Vr*hphi;
            real Vcrossh_phi = Vr*hth - Vth*hr;

            Uc(MX1,k,j,i) += dt * Vc(RHO,k,j,i) * Vcrossh_r;
            Uc(MX2,k,j,i) += dt * Vc(RHO,k,j,i) * Vcrossh_th;
            Uc(MX3,k,j,i) += dt * Vc(RHO,k,j,i) * Vcrossh_phi;
    });
}

// Both potentials already normalized by r_g
void EinsteinPotential(DataBlock &data, const real t, IdefixArray1D<real> &x1, IdefixArray1D<real> &x2, IdefixArray1D<real> &x3, IdefixArray3D<real> &phi) {
    idefix_for("EinsteinPotential",0,data.np_tot[KDIR],0,data.np_tot[JDIR],0,data.np_tot[IDIR],
        KOKKOS_LAMBDA (int k, int j, int i) {
            real r = x1(i);
            phi(k,j,i) = - 1/r - 3/pow(r,2);
    });
}

void KeplerPotential(DataBlock &data, const real t, IdefixArray1D<real> &x1, IdefixArray1D<real> &x2, IdefixArray1D<real> &x3, IdefixArray3D<real> &phi) {
    idefix_for("KeplerPotential",0,data.np_tot[KDIR],0,data.np_tot[JDIR],0,data.np_tot[IDIR],
        KOKKOS_LAMBDA (int k, int j, int i) {
            real r = x1(i);
            phi(k,j,i) = - 1/r;
    });
}

void ComputeUserVars(DataBlock & data, UserDefVariablesContainer &variables) {
    DataBlockHost d(data);
    d.SyncFromDevice();

    IdefixArray3D<real> scrh("Scratch", data.np_tot[KDIR], data.np_tot[JDIR], data.np_tot[IDIR]);
    IdefixArray3D<real>::HostMirror scrhHost = Kokkos::create_mirror_view(scrh);
    Kokkos::deep_copy(scrhHost,scrh);

    IdefixHostArray3D<real> InvDt = variables["InvDt"];
    IdefixHostArray3D<real> Vperp = variables["Vperp"];
    IdefixHostArray3D<real> vCrosshx1 = variables["vCrosshx1"];
    IdefixHostArray3D<real> vCrosshx2 = variables["vCrosshx2"];
    IdefixHostArray3D<real> vCrosshx3 = variables["vCrosshx3"];
    IdefixHostArray3D<real> mu = variables["mu"];

    GravityPotential gravity = gravityGlob;
    real spin = spinGlob;
    real beta_0 = tiltGlob * M_PI / 180;
    // -tilt so that the initial precession is zero
    real Sx = spin * sin(-beta_0);
    real Sy = ZERO_F;
    real Sz = spin * cos(-beta_0);

    real epsilon = epsilonGlob;

    for(int k = d.beg[KDIR]; k < d.end[KDIR] ; k++) {
        for(int j = d.beg[JDIR]; j < d.end[JDIR] ; j++) {
            for(int i = d.beg[IDIR]; i < d.end[IDIR] ; i++) {
                real r = d.x[IDIR](i);
                real th = d.x[JDIR](j);
                real phi = d.x[KDIR](k);

                InvDt(k,j,i) = d.InvDt(k,j,i);
                
                real grad_Phi;
                switch (gravity) {
                    case GravityPotential::Kepler:
                        grad_Phi = 1/pow(r,2);
                    break;
                    case GravityPotential::Einstein:
                        grad_Phi = 1/pow(r,2) + 6/pow(r,3);
                    break;
                }
                real VK = sqrt(r * grad_Phi);
                Vperp(k,j,i) = sqrt(pow(d.Vc(VX2,k,j,i), 2) + pow(d.Vc(VX3,k,j,i), 2)) / VK;

                real Sr = sin(th)*cos(phi)*Sx + sin(th)*sin(phi)*Sy + cos(th)*Sz;
                real Sth = cos(th)*cos(phi)*Sx + cos(th)*sin(phi)*Sy - sin(th)*Sz;
                real Sphi = - sin(phi)*Sx + cos(phi)*Sy;
                real hr = -4*Sr / pow(r,3);
                real hth = 2*Sth / pow(r,3);
                real hphi = 2*Sphi / pow(r,3);
                // idfx::cout << "this point" << std::endl;
                vCrosshx1(k,j,i) = d.Vc(VX2,k,j,i)*hphi - d.Vc(VX3,k,j,i)*hth;
                vCrosshx2(k,j,i) = d.Vc(VX3,k,j,i)*hr - d.Vc(VX1,k,j,i)*hphi;
                vCrosshx3(k,j,i) = d.Vc(VX1,k,j,i)*hth - d.Vc(VX2,k,j,i)*hr;

                real cs = epsilon/sqrt(r);
                real p_th = d.Vc(RHO,k,j,i) * pow(cs, 2);
                real B = sqrt(pow(d.Vc(BX1,k,j,i), 2) + pow(d.Vc(BX2,k,j,i), 2) + pow(d.Vc(BX3,k,j,i), 2));
                real p_mag = pow(B, 2) / 2;
                mu(k,j,i) = p_mag / p_th;
            }
        }
    }
}

void CoarsenFunction(DataBlock &data) {
    IdefixArray2D<int> coarseningLevel = data.coarseningLevel[KDIR];
    IdefixArray1D<real> th = data.x[JDIR];
    idefix_for("set_coarsening", 0, data.np_tot[JDIR], 0, data.np_tot[IDIR],
                KOKKOS_LAMBDA(int j, int i) {
                    int c = 1.0 / std::abs(sin(th(j)));
                    if(c > 3) c = 3;
                    coarseningLevel(j,i) = c;
                });
}

Setup::Setup(Input &input, Grid &grid, DataBlock &data, Output &output) {
    rInGlob = input.Get<real>("Grid", "X1-grid", 1);
    rOutGlob = input.Get<real>("Grid", "X1-grid", 4);
    thInGlob = input.Get<real>("Grid", "X2-grid", 1);
    thOutGlob = input.Get<real>("Grid", "X2-grid", 4);
    epsilonGlob = input.Get<real>("Setup", "epsilon", 0);
    densityFloorGlob = input.Get<real>("Setup", "densityFloor", 0);
    A0Glob = input.Get<real>("Setup", "A0", 0);
    NrGlob = input.Get<real>("Setup", "Nr", 0);
    NthGlob = input.Get<real>("Setup", "Nth", 0);
    ampGlob = input.Get<real>("Setup", "amp", 0);
    if (input.Get<std::string>("Setup", "gravity", 0) == "Kepler") gravityGlob = GravityPotential::Kepler;
    else if (input.Get<std::string>("Setup", "gravity", 0) == "Einstein") gravityGlob = GravityPotential::Einstein;
    else IDEFIX_ERROR("Input correct gravity potential.");
    tiltGlob = input.Get<real>("Setup", "tilt", 0);
    spinGlob = input.Get<real>("Setup", "spin", 0);

    data.hydro->EnrollInternalBoundary(&InternalBoundary);
    data.hydro->EnrollIsoSoundSpeed(&MySoundSpeed);
    switch (gravityGlob) {
        case GravityPotential::Kepler:
            data.gravity->EnrollPotential(&KeplerPotential);
        break;
        case GravityPotential::Einstein:
            data.gravity->EnrollPotential(&EinsteinPotential);
        break;
    }
    data.hydro->EnrollUserSourceTerm(&GravitomagneticTerm);

    analysis = new Analysis(input, grid, data);
    output.EnrollAnalysis(&AnalysisFunction);
    output.EnrollUserDefVariables(&ComputeUserVars);
    if (data.haveGridCoarsening) {
        data.EnrollGridCoarseningLevels(&CoarsenFunction);
    }
}

void Setup::InitFlow(DataBlock &data) {
    DataBlockHost d(data);
    real epsilon = epsilonGlob;
    real densityFloor = densityFloorGlob;
    GravityPotential gravity = gravityGlob;

    real r, th;
    real rIn = rInGlob;
    real rOut = rOutGlob;
    real thIn = thInGlob;
    real thOut = thOutGlob;
    real A0 = A0Glob;
    real Nr = NrGlob;
    real Nth = NthGlob;
    IdefixHostArray4D<real> A = IdefixHostArray4D<real>("Setup_VectorPotential", 3, data.np_tot[KDIR], data.np_tot[JDIR], data.np_tot[IDIR]);
    real amp = ampGlob;
    std::default_random_engine generator(0);
    std::normal_distribution<real> normal_distrib(0.,1.);

    for(int k = 0; k < d.np_tot[KDIR]; k++) {
        for(int j = 0; j < d.np_tot[JDIR]; j++) {
            for(int i = 0; i < d.np_tot[IDIR]; i++) {           
                r = d.x[IDIR](i);
                th = d.x[JDIR](j);

                real R = r*sin(th);
                real cs = epsilon/sqrt(r);
                
                // has to be renormalized to start at one in the midplane at the inner boundary
                real rho = 1.0/(R/rIn * sqrt(R/rIn)) * exp(1.0/pow(cs,2) * (1.0/r - 1.0/R));
                if (rho > densityFloor) {
                    d.Vc(RHO,k,j,i) = rho;
                }
                else {
                    d.Vc(RHO,k,j,i) = densityFloor;
                }
                
                d.Vc(VX1,k,j,i) = cs * sin(th) * amp * normal_distrib(generator);
                d.Vc(VX2,k,j,i) = ZERO_F;
                real grad_Phi;
                switch (gravity) {
                    case GravityPotential::Kepler:
                        grad_Phi = 1/pow(r,2);
                    break;
                    case GravityPotential::Einstein:
                        grad_Phi = 1/pow(r,2) + 6/pow(r,3);
                    break;
                }
                d.Vc(VX3,k,j,i) = sqrt(r * pow(sin(th), 2) * grad_Phi);

                d.Vs(BX1s,k,j,i) = 0.0;
                d.Vs(BX2s,k,j,i) = 0.0;
                d.Vs(BX3s,k,j,i) = 0.0;
                
                // No need to be renormalized since it will be differentiated: the only thing to look for is A0 to have the right beta
                A(IDIR,k,j,i) = 0.0;
                A(JDIR,k,j,i) = 0.0;

                real Lr = (r - rIn) / (rOut - rIn);
                real Lth = (th - thIn) / (thOut - thIn);
                real p_gas = d.Vc(RHO,k,j,i) * pow(cs, 2);
                real p_min = densityFloor * pow(cs, 2);
                if (p_gas - p_min > 0) {
                    A(KDIR,k,j,i) = A0 * sqrt(p_gas - p_min) * pow(r/rIn,2)*sin(th) * sin(M_PI * Nr * Lr) * sin(M_PI * Nth * Lth);
                }
                else {
                    A(KDIR,k,j,i) = ZERO_F;
                }
            }
        }
    }

    d.MakeVsFromAmag(A);

    d.SyncToDevice();
}