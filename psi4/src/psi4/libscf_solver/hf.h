/*
 * @BEGIN LICENSE
 *
 * Psi4: an open-source quantum chemistry software package
 *
 * Copyright (c) 2007-2026 The Psi4 Developers.
 *
 * The copyrights for code used from other parties are included in
 * the corresponding files.
 *
 * This file is part of Psi4.
 *
 * Psi4 is free software; you can redistribute it and/or modify
 * it under the terms of the GNU Lesser General Public License as published by
 * the Free Software Foundation, version 3.
 *
 * Psi4 is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU Lesser General Public License for more details.
 *
 * You should have received a copy of the GNU Lesser General Public License along
 * with Psi4; if not, write to the Free Software Foundation, Inc.,
 * 51 Franklin Street, Fifth Floor, Boston, MA 02110-1301 USA.
 *
 * @END LICENSE
 */

#ifndef HF_H
#define HF_H

#include <limits>
#include <utility>
#include <vector>
#include <functional>
#include "psi4/libmints/wavefunction.h"
#include "psi4/libmints/vector3.h"
#include "psi4/psi4-dec.h"

#include "psi4/libscf_solver/basehf.h"

#ifdef USING_OpenTrustRegion
namespace OTR {
    #include "opentrustregion.h"
}
#endif

namespace psi {
using PerturbedPotentialFunction = std::function<SharedMatrix(SharedMatrix)>;
using PerturbedPotentials = std::map<std::string, PerturbedPotentialFunction>;
class Vector;
class JK;
class PCM;
class SuperFunctional;
class VBase;
class BasisSet;
class DIISManager;
class PSIO;
namespace scf {

class HF : public BaseHF, public Wavefunction {
   protected:
    // Prefer BaseHF's copies over BaseWavefunction's for these names.
    using BaseHF::nelectron_;
    using BaseHF::multiplicity_;

    /// The kinetic energy matrix
    SharedMatrix T_;
    /// The 1e potential energy matrix
    SharedMatrix V_;
    /// A temporary spot for the H matrix
    SharedMatrix Horig_;
    /// The DFT potential matrices (nice naming scheme)
    SharedMatrix Va_;
    SharedMatrix Vb_;
    /// The orthogonalization matrix (symmetric or canonical)
    SharedMatrix X_;
    /// List of external potentials to add to Fock matrix and updated at every iteration
    /// e.g. PCM potential
    std::vector<SharedMatrix> external_potentials_;

    /// Map of external potentials/perturbations to add to the CPSCF two-electron contribution
    /// e.g. PCM or PE potential
    PerturbedPotentials external_cpscf_perturbations_;

    /// Old C Alpha matrix (if needed for MOM)
    SharedMatrix Ca_old_;
    /// Old C Beta matrix (if needed for MOM)
    SharedMatrix Cb_old_;

    /// User defined orbitals
    SharedMatrix guess_Ca_;
    SharedMatrix guess_Cb_;

    // Q: right now, thresholds are removed from Wfn since only appear once, py-side.
    //    should we instead store here the E & D to which SCF was converged?

    /// Basis list for SAD
    std::vector<std::shared_ptr<BasisSet>> sad_basissets_;
    std::vector<std::shared_ptr<BasisSet>> sad_fitting_basissets_;

    /// DOCC vector from input (if found)
    bool input_docc_;

    /// SOCC vector from input (if found)
    bool input_socc_;

    /// Whether its broken symmetry solution or not
    bool broken_symmetry_;

    // Initial SAD doubly occupied may be more than ndocc
    Dimension original_nalphapi_;
    Dimension original_nbetapi_;
    int original_nalpha_;
    int original_nbeta_;

    /// Mapping arrays
    int* so2symblk_;
    int* so2index_;

    /// The soon to be ubiquitous JK object
    std::shared_ptr<JK> jk_;

    /// Frac started? (Same thing as frac_performed_)
    bool frac_performed_;
    /// The orbitals _before_ scaling needed for Frac
    SharedMatrix unscaled_Ca_;
    SharedMatrix unscaled_Cb_;

    // parameters for hard-sphere potentials
    double radius_;     // radius of spherical potential
    double thickness_;  // thickness of spherical barrier
    int r_points_;      // number of radial integration points
    int theta_points_;  // number of colatitude integration points
    int phi_points_;    // number of azimuthal integration points

    // CPHF info
    int cphf_nfock_builds_;
    bool cphf_converged_;

    /// Edit matrices if we are doing canonical orthogonalization
    virtual void prepare_canonical_orthogonalization() { return; }

    /// Prints the orbital occupation
    void print_occupation();

    /// Common initializer
    void common_init() override;
    /// Part of the common initializer that runs after subclass specific tasks
    void subclass_init();
    /// Construct the DFT potential.
    virtual void setup_potential() { throw PSIEXCEPTION("setup_potential virtual"); };

    /// Maximum overlap method for prevention of oscillation/excited state SCF
    void MOM();
    /// Start the MOM algorithm (requires one iteration worth of setup)
    void MOM_start();
    /// Perform MOM operations for a single spincase
    void MOM_spincase(const Dimension& npi, Vector& orb_energies, Matrix& old_C, Matrix& new_C);

    /// Fractional occupation UHF/UKS
    void frac();

    /// The occupation the aufbau principle gives for the current orbital energies, as
    /// (alpha, beta) counts per irrep, without assigning it. Used by find_occupation() through next_occupation().
    std::pair<Dimension, Dimension> aufbau_occupation() const;

    /// Determine how many core and virtual orbitals to freeze
    void compute_fcpi();

    /// Prints the orbitals energies and symmetries (helper method)
    void print_orbital_pairs(const char* header, std::vector<std::pair<double, std::pair<std::string, int>>> orbs);

    /// SAD Guess and propagation
    virtual void compute_SAD_guess(bool natorb);
    /// Huckel guess
    virtual void compute_huckel_guess(bool updated_rule);
    /// Forms the SAPGAU guess
    virtual void compute_sapgau_guess();

    /** Transformation, diagonalization, and backtransform of Fock matrix */
    virtual void diagonalize_F(const SharedMatrix& F, SharedMatrix& C, std::shared_ptr<Vector>& eps);

    /** Form Fia (for DIIS) **/
    virtual SharedMatrix form_Fia(SharedMatrix Fso, SharedMatrix Cso, const Dimension& noccpi);

    /** Performs any operations required for a incoming guess **/
    virtual void format_guess();

   public:
    HF(SharedWavefunction ref_wfn, std::shared_ptr<SuperFunctional> funct, Options& options,
       std::shared_ptr<PSIO> psio);

    ~HF() override;

    /// Frac performed current iteration?
    bool frac_performed() const { return frac_performed_; }
    void set_frac_performed(bool tf) { frac_performed_ = tf; }

    /// Run the SCF through OpenOrbitalOptimizer. Returns whether it stopped at the
    /// second-order handoff point rather than finishing the SCF itself.
    virtual bool openorbital_scf() { throw PSIEXCEPTION("openorbital_scf is virtual; it has not been implemented for your class"); };

    /// What the last OpenOrbitalOptimizer iteration reached: the energy change it reported and
    /// the orbital gradient, scaled as the first-order loop measures it. Recorded as the
    /// convergence callback goes past, because a FAIL_ON_MAXITER throw leaves before the
    /// solver's orbitals are copied into Ca_ -- the wavefunction still holds the guess, so
    /// nothing downstream can measure what the run actually reached. NaN until one has run.
    double ooo_final_energy_delta() const { return ooo_final_energy_delta_; }
    double ooo_final_d_rms() const { return ooo_final_d_rms_; }
    double ooo_final_energy_delta_ = std::numeric_limits<double>::quiet_NaN();
    double ooo_final_d_rms_ = std::numeric_limits<double>::quiet_NaN();

    /// Runs the SCF using OpenTrustRegion to the energy and orbital-gradient thresholds given,
    /// which are the driver's E_/D_CONVERGENCE unless iterations() was handed others. Returns
    /// the solver's error code (0 on success) rather than throwing, so the driver can honour
    /// FAIL_ON_MAXITER.
    int opentrustregion_scf(double e_conv, double d_conv, bool restart = false);

    /// Total energy at each OpenTrustRegion macro-iteration, so the Python driver can
    /// report SCF ITERATIONS / SCF TOTAL ENERGIES the same way the internal solver does.
    const std::vector<double>& otr_iteration_energies() const { return otr_iteration_energies_; }
    std::vector<double> otr_iteration_energies_;

    /// Whether OpenTrustRegion stopped at its floating-point precision floor with *neither*
    /// half of this SCF's convergence test met. Not an error code: the solver reports success.
    /// Meeting one half and missing the other is ordinary at the floor and is reported in the
    /// output rather than flagged here, so this means the orbitals are genuinely unconverged.
    bool otr_stopped_short() const { return otr_stopped_short_; }
    bool otr_stopped_short_ = false;

    /// The orbital gradient and energy change OpenTrustRegion finished on, for sizing the
    /// first-order polish and for reporting what precision was actually reached.
    double otr_final_grad_rms() const { return otr_final_grad_rms_; }
    double otr_final_energy_delta() const { return otr_final_energy_delta_; }
    double otr_final_grad_rms_ = 0.0;
    double otr_final_energy_delta_ = 0.0;

    /// The message of a C++ exception a callback caught rather than let unwind through
    /// OpenTrustRegion's Fortran frames, for the driver to report. Empty if none was raised.
    const std::string& otr_callback_error() const { return otr_callback_error_; }
    std::string otr_callback_error_;

#ifdef USING_OpenTrustRegion
    /// OpenTrustRegion's iteration log in its own format, held back for printing.
    std::string otr_log_;
    /// The solver state, refreshed by OTR before each callback, so a macro iteration
    /// can report its microiteration count as internal SOSCF does. Null outside a solve.
    const OTR::solver_state_type* otr_state_ = nullptr;
    /// How many times OTR has called back with a new point this solve. Its own macro counter
    /// is only advanced after the callback returns, so this is what says which macro
    /// iteration the callback is reporting.
    int otr_macro_calls_ = 0;
    /// Whether this run is an occupation restart, whose first macro iteration is a J/K build
    /// no row has reported yet. On the first run that point is the handoff, already printed.
    bool otr_restart_ = false;
    /// The energy the previous run finished on. A restart has no earlier point of its own, so
    /// this is the baseline both its first row and the end-of-run energy test measure against.
    double otr_restart_prev_func_ = 0.0;

    void otr_record_iteration(OTR::c_real func);
    bool otr_converged() const;
    virtual OTR::c_int otr_update_orbs(const OTR::c_real* kappa, OTR::c_real* func, OTR::c_real* grad,
                                       OTR::c_real* h_diag, OTR::hess_x_fp* hess_x_fp) {
        throw PSIEXCEPTION("OpenTrustRegion interface has not been implemented for your class");
    };
    virtual OTR::c_int otr_hess_x(const OTR::c_real* x, OTR::c_real* out) {
        throw PSIEXCEPTION("OpenTrustRegion interface has not been implemented for your class");
    };
    virtual OTR::c_int otr_obj_func(const OTR::c_real* kappa, OTR::c_real* func) {
        throw PSIEXCEPTION("OpenTrustRegion interface has not been implemented for your class");
    };

    /// The number of non-redundant parameters
    virtual int otr_n_param()  {
        throw PSIEXCEPTION("OpenTrustRegion interface has not been implemented for your class");
    };
    int otr_n_param_ = 0;

    /// The orbital gradient at the current orbitals, measured as compute_orbital_gradient in
    /// the Python driver measures it for the first-order iterations, so that D_CONVERGENCE
    /// means the same thing for OpenTrustRegion. Its own parameter gradient is scaled differently.
    virtual double otr_orbital_gradient() {
        throw PSIEXCEPTION("OpenTrustRegion interface has not been implemented for your class");
    };

    /// Cached convergence quantities for OpenTrustRegion custom convergence checks. Initialized
    /// here because opentrustregion_scf reads otr_curr_func_ before any callback has set it.
    bool otr_has_prev_func_ = false;
    bool otr_has_curr_func_ = false;
    double otr_prev_func_ = 0.0;
    double otr_curr_func_ = 0.0;
    double otr_grad_rms_ = 0.0;
    double otr_e_conv_ = 0.0;
    double otr_d_conv_ = 0.0;
#endif

    // Q: MOM_started_ was ditched b/c same info as MOM_performed_

    /// Check the stability of the wavefunction, and correct (if requested)
    /// For UHF, this is defined Python-side. The other methods should be joining it.
    virtual bool stability_analysis();

    /// Check MO phases
    void check_phases();

    /// Prints the orbitals in arbitrary order (works with MOM)
    void print_orbitals() override;

    /// Prints some opening information
    void print_header();

    /** Compute/print spin contamination information (if unrestricted) **/
    void print_stability_analysis(std::vector<std::pair<double, int>>& vec) const;

    virtual void compute_spin_contamination();

    /// The JK object (or null if it has been deleted)
    std::shared_ptr<JK> jk() const { return jk_; }

    /// Sets the internal JK object (expert)
    void set_jk(std::shared_ptr<JK> jk);

    /* Builds the correct JK object. This is a new function defined so that the
    * python side no longer constructs the JK object separately from wfn.
    * ComplexJKs should be built for ComplexWavefunctions. However, any mechanism
    * to determine if ComplexJK is requested within JK::build_JK is smelly.
    *   1. We could infer a ComplexJK with `REFERENCE CGHF`, but every new complex
    *      reference would require an addition to this list.
    *   2. We could add another option for `IS_COMPLEX`, but being a global option
    *      anyone could change it. (not obvious what the source of truth is)
    *   3. We could pass in the wfn directly to Build_JK and do RTTI. This works
    *      but is awfuly smelly too *insert foghorn sound*
    * Here, we build the correct JK via an overriden pure virtual function.
    * Notice the const qualifier: This doesn't change `HF::jk_`. A downside
    * to this approach is that shared ptrs are not covariant, meaning
    * a bit more work is required to upcast JK/ComplexJK --> BaseJK.
    */
    std::shared_ptr<JK> build_jk(size_t memory) const;

    /// The DFT Potential object (or null if it has been deleted)
    /// This needs to be virtual so that subclasses can enforce their
    /// particular potential's derived class.
    virtual std::shared_ptr<VBase> V_potential() const = 0;

    /// Returns the occupation vectors
    std::shared_ptr<Vector> occupation_a() const;
    std::shared_ptr<Vector> occupation_b() const;

    /// Save the current density and energy.
    virtual void save_density_and_energy();

    /// Reset to the user-specified DOCC/SOCC if any, and zero's otherwise.
    /// Fractional occupation requires this.
    void reset_occupation();

    /// Compute energy for the iteration.
    double compute_E() override;

    /** Applies second-order convergence acceleration */
    virtual int soscf_update(double soscf_conv, int soscf_min_iter, int soscf_max_iter, bool soscf_print);

    /// Figure out how to occupy the orbitals in the absence of DOCC and SOCC
    void find_occupation();

    /// What find_occupation() would leave the occupation as, without changing anything, for
    /// a caller that has to know whether it is about to move. MOM and a given DOCC/SOCC each
    /// keep the occupation already set, so only the aufbau branch can move it.
    std::pair<Dimension, Dimension> next_occupation() const;

    /** Performs DIIS extrapolation */
    virtual bool diis(double dnorm) { return false; }

    /** Compute the orbital gradient */
    virtual double compute_orbital_gradient(bool save_diis, int max_diis_vectors) { return 0.0; }

    /** Applies damping to the density update */
    virtual void damping_update(double);

    /// Clears memory and closes files (Should they be open) prior to correlated code execution
    /// Derived classes override it for additional operations and then call HF::finalize()
    virtual void finalize();

    /// Semicanonicalizes ROHF/CUHF orbitals, breaking the alpha-beta degeneracy
    /// On entrance, there's only one set of orbitals and orbital energies.  On
    /// exit, the alpha and beta Fock matrices correspond to those in the semicanonical
    /// basis, and there are distinct alpha and beta C and epsilons, also in the
    /// semicanonical basis.
    virtual void semicanonicalize();

    /// Renormalize orbitals to 1.0 before saving
    void frac_renormalize();
    void frac_helper();

    /// Form core Hamiltonian
    void form_H() override;

    /// Form the S^{1/2} orthogonalization matrix
    void form_Shalf() override;

    /// Compute the MO coefficients (C_) using level shift, including update Aufbau occupation
    void form_C(double shift = 0.0) override;

    /// Compute initial MO coefficients (default calls form_C)
    void form_initial_C() override { form_C(); }

    /// Form the density matrix from the current orbitals
    void form_D() override;

    /// Form the Kohn-Sham potential matrix from the current density
    void form_V() override;

    /// Form the Fock matrix
    void form_F() override;

    /// Form the initial Fock matrix (default calls form_F)
    void form_initial_F() override { form_F(); }

    /// Form the G (J-K) matrix
    void form_G() override;

    /// Do any needed integral JK setup
    virtual void initialize_gtfock_jk();

    /// Form the guess (guarantees C, D, and E)
    virtual void guess();

    /** Compute the MO coefficients (C_) using level shift, leaving the occupation alone.
        form_C is this followed by find_occupation. Generally, use form_C, but this can
        be useful when having already optimized against a particular occupation, one wants
        to diagonalize to update the orbitals without having the aufbau rule reassign underneath it. */
    virtual void diagonalize_orbitals(double shift = 0.0);
    /** Form X'(FDS - SDF)X (for DIIS) **/
    virtual SharedMatrix form_FDSmSDF(SharedMatrix Fso, SharedMatrix Dso);

    /** Rotates orbitals inplace C' = C exp(U), U = antisymmetric matrix from x */
    void rotate_orbitals(SharedMatrix C, const SharedMatrix x);

    /// Hessian-vector computers and solvers
    virtual std::vector<SharedMatrix> onel_Hx(std::vector<SharedMatrix> x);
    virtual std::vector<SharedMatrix> twoel_Hx(std::vector<SharedMatrix> x, bool combine = true,
                                               std::string return_basis = "MO");
    virtual std::vector<SharedMatrix> cphf_Hx(std::vector<SharedMatrix> x);
    virtual std::vector<SharedMatrix> cphf_solve(std::vector<SharedMatrix> x_vec, double conv_tol = 1.e-4,
                                                 int max_iter = 10, int print_lvl = 1);

    // CPHF data
    bool cphf_converged() { return cphf_converged_; }
    int cphf_nfock_builds() { return cphf_nfock_builds_; }

    // Return the DFT potenitals
    SharedMatrix Va() { return Va_; }
    SharedMatrix Vb() { return Vb_; }

    // Set guess occupied orbitals, nalpha and nbeta will be taken from the number of passed in eigenvectors
    void guess_Ca(SharedMatrix Ca) { guess_Ca_ = Ca; }
    void guess_Cb(SharedMatrix Cb) { guess_Cb_ = Cb; }

    // SAD information
    void set_sad_basissets(std::vector<std::shared_ptr<BasisSet>> basis_vec) { sad_basissets_ = basis_vec; }
    void set_sad_fitting_basissets(std::vector<std::shared_ptr<BasisSet>> basis_vec) {
        sad_fitting_basissets_ = basis_vec;
    }

    // External potentials
    void clear_external_potentials() { external_potentials_.clear(); }
    void push_back_external_potential(const SharedMatrix& Vext) { external_potentials_.push_back(Vext); }
    void set_external_cpscf_perturbation(const std::string name, PerturbedPotentialFunction fun) {
        external_cpscf_perturbations_[name] = fun;
    }
    void clear_external_cpscf_perturbations() { external_cpscf_perturbations_.clear(); }
    void compute_fvpi();
};

#ifdef USING_OpenTrustRegion
extern "C" OTR::obj_func_fn otr_obj_func_wrapper;
extern "C" OTR::hess_x_fn otr_hess_x_wrapper;
extern "C" OTR::update_orbs_fn otr_update_orbs_wrapper;
extern "C" OTR::conv_check_fn otr_conv_check_wrapper;
#endif

}  // namespace scf
}  // namespace psi

#endif
