
#!/usr/bin/env python3

import csv
import traceback
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from cffi import FFI


# ============================================================
# 1. DIRECTORIES
# ============================================================

ROOT = Path(__file__).resolve().parent

LIBRARY = ROOT.parent / "libmodel.so"

OUTPUT = ROOT / "Scan_alpha_attractor_E_model"

OUTPUT.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. NUMERICAL SETTINGS
# ============================================================

KP = 0.05

EM_STEP = 1e-5
NREALZ = 2048

KMAX = 2.0
KMIN = -6.0
POINTS_K = 300

NP_AUTOCALC = 1
VERBOSITY = 1

WANT_FP = 1
WI2EASY = 1


# ============================================================
# 3. MODEL PARAMETERS
# ============================================================

GST = 106.75

NP = 1.0

THERM = 1
RAD_NOISE = 0

ALPHA = 1.0
N = 1.0

# Legacy parameters
P = 3
C = 0


# ============================================================
# 4. TARGET SCALAR AMPLITUDE
# ============================================================

AS_TARGET = 2.105e-9


# ============================================================
# 5. PARAMETER SCAN
# ============================================================

# Initial dissipative parameter
QINI_VALUES = np.logspace(-10, 2, 25)

# Initial inflaton field
PHIINI_VALUES = np.linspace(2.0, 30.0, 25)


# ============================================================
# 6. V0 NORMALIZATION SETTINGS
# ============================================================

# Initial reference value
V0_REF = 2.05237e-15

# Search interval in log10(V0)
LOGV0_HALF_WIDTH = 6.0

# Number of points used to find a valid bracket
N_BRACKET = 25

# Root-finding precision
XTOL = 1e-8

RTOL = 1e-8

MAXITER = 100


# ============================================================
# 7. SPECTRUM VALIDATION
# ============================================================

def validate_spectrum(k, Pk, PT):

    k = np.asarray(k, dtype=float)
    Pk = np.asarray(Pk, dtype=float)

    if len(k) < 10:
        raise RuntimeError("Insufficient spectrum points.")

    if not np.all(np.isfinite(k)):
        raise RuntimeError("Non-finite k values.")

    if not np.all(np.isfinite(Pk)):
        raise RuntimeError("Non-finite power spectrum.")

    if np.any(k <= 0):
        raise RuntimeError("Non-positive k values.")

    if np.any(Pk <= 0):
        raise RuntimeError("Non-positive scalar spectrum.")

    # SWIM uses Plist = 1 as an error fallback
    if np.all(Pk == 1.0):
        raise RuntimeError("SWIM returned the fallback spectrum.")

    if not np.isfinite(PT) or PT <= 0:
        raise RuntimeError("Invalid tensor power spectrum.")

    if KP < np.min(k) or KP > np.max(k):
        raise RuntimeError("Pivot scale outside calculated spectrum.")

    return k, Pk


# ============================================================
# 8. CALCULATE SCALAR AMPLITUDE
# ============================================================

def calculate_As(k, Pk):

    logk = np.log(k)
    logP = np.log(Pk)

    logkp = np.log(KP)

    logAs = np.interp(
        logkp,
        logk,
        logP
    )

    return np.exp(logAs)


# ============================================================
# 9. CALCULATE ns AND r
# ============================================================

def calculate_observables(k, Pk, PT):

    logk = np.log(k)
    logP = np.log(Pk)

    logkp = np.log(KP)

    # Local quadratic fit around pivot
    x = logk - logkp

    mask = np.abs(x) <= 0.5

    if np.count_nonzero(mask) < 5:
        raise RuntimeError(
            "Insufficient points around pivot for ns."
        )

    coeff = np.polyfit(
        x[mask],
        logP[mask],
        deg=2
    )

    # d ln(P_R) / d ln(k) at pivot
    ns = 1.0 + coeff[1]

    As = calculate_As(k, Pk)

    r = PT / As

    return As, ns, r


# ============================================================
# 10. CFFI INTERFACE
# ============================================================

ffi = FFI()

ffi.cdef("""
    void model(
        double phi_ini,
        double gst,
        double Q_ini,
        double V0,
        double alpha,
        double n,
        double Np,
        int p,
        int c,
        int therm,
        int rad_noise
    );

    void set_globals(
        double kpivot,
        double Em_h,
        int N_realizations,
        double kmax,
        double kmin,
        int points_bw_k,
        int Np_calc,
        int verbosity,
        int FP_approach,
        int want_wi2easy
    );

    int get_npts();

    double* get_klist();
    double* get_Plist();

    void clear_P();
    void clear_k();

    void write_Bg(const char* fname);

    double get_Qstar();
    double get_phistar();
    double get_Tstar();
    double get_Npivot();

    extern double PT_kp;
""", override=True)


lib = ffi.dlopen(str(LIBRARY))


# ============================================================
# 11. INITIALIZE SWIM
# ============================================================

lib.set_globals(
    KP,
    EM_STEP,
    NREALZ,
    KMAX,
    KMIN,
    POINTS_K,
    NP_AUTOCALC,
    VERBOSITY,
    WANT_FP,
    WI2EASY
)


# ============================================================
# 12. RUN ONE SWIM CALCULATION
# ============================================================

def run_model(phi_ini, Q_ini, V0):

    # Clear previous execution
    lib.clear_P()
    lib.clear_k()

    # Execute SWIM
    lib.model(
        float(phi_ini),
        GST,
        float(Q_ini),
        float(V0),
        ALPHA,
        N
        NP,
        P,
        C,
        THERM,
        RAD_NOISE
    )

    # Retrieve scalar spectrum
    npts = lib.get_npts()

    if npts < 10:
        raise RuntimeError(
            f"Invalid number of spectrum points: {npts}"
        )

    k = np.asarray(
        ffi.unpack(lib.get_klist(), npts),
        dtype=float
    )

    Pk = np.asarray(
        ffi.unpack(lib.get_Plist(), npts),
        dtype=float
    )

    # Tensor amplitude
    PT = float(lib.PT_kp)

    # Validate spectrum
    k, Pk = validate_spectrum(k, Pk, PT)

    # Background quantities at pivot
    Qstar = float(lib.get_Qstar())

    phistar = float(lib.get_phistar())

    Tstar = float(lib.get_Tstar())

    Npivot = float(lib.get_Npivot())

    if not np.isfinite(Qstar) or Qstar <= 0:
        raise RuntimeError("Invalid Qstar.")

    if not np.isfinite(Npivot) or Npivot <= 0:
        raise RuntimeError("Invalid Npivot.")

    # Calculate observables
    As, ns, r = calculate_observables(
        k,
        Pk,
        PT
    )

    return {
        "V0": V0,
        "alpha": ALPHA,
        "n": N,
        "As": As,
        "ns": ns,
        "r": r,
        "PT": PT,
        "Qstar": Qstar,
        "phistar": phistar,
        "Tstar": Tstar,
        "Npivot": Npivot,
        "k": k,
        "Pk": Pk
    }


# ============================================================
# 13. NORMALIZATION FUNCTION
# ============================================================

def normalization_function(
    logV0,
    phi_ini,
    Q_ini,
    cache
):

    # Work in logarithmic V0
    V0 = 10.0**logV0

    # Reuse previously calculated values
    key = round(logV0, 12)

    if key in cache:
        return cache[key]["f"]

    result = run_model(
        phi_ini,
        Q_ini,
        V0
    )

    As = result["As"]

    # Logarithmic residual
    residual = np.log(As / AS_TARGET)

    cache[key] = {
        "f": residual,
        "result": result
    }

    print(
        f"    log10(V0)={logV0:.8f} "
        f"As={As:.6e} "
        f"residual={residual:+.6e}"
    )

    return residual


# ============================================================
# 14. FIND BRACKET FOR V0
# ============================================================

def find_V0_bracket(phi_ini, Q_ini, cache):

    center = np.log10(V0_REF)

    logV0_grid = np.linspace(
        center - LOGV0_HALF_WIDTH,
        center + LOGV0_HALF_WIDTH,
        N_BRACKET
    )

    valid_points = []

    for logV0 in logV0_grid:

        try:

            f = normalization_function(
                logV0,
                phi_ini,
                Q_ini,
                cache
            )

            valid_points.append(
                (logV0, f)
            )

        except Exception as exc:

            print(
                f"    Invalid trial V0={10**logV0:.4e}: {exc}"
            )

    if len(valid_points) < 2:
        raise RuntimeError(
            "Not enough valid V0 evaluations."
        )

    valid_points.sort(key=lambda x: x[0])

    # Search for sign changes
    brackets = []

    for left, right in zip(
        valid_points[:-1],
        valid_points[1:]
    ):

        x1, f1 = left
        x2, f2 = right

        if f1 == 0:
            return x1, x1

        if f1 * f2 < 0:

            brackets.append(
                (x1, x2)
            )

    if not brackets:
        raise RuntimeError(
            "Could not bracket the As normalization root."
        )

    # Choose the bracket closest to reference V0
    bracket = min(
        brackets,
        key=lambda b: abs(
            0.5 * (b[0] + b[1]) - center
        )
    )

    return bracket


# ============================================================
# 15. NORMALIZE V0 FOR ONE (Q_ini, phi_ini)
# ============================================================

def normalize_V0(phi_ini, Q_ini):

    print("\nSearching V0 normalization:")
    print(f"    Q_ini  = {Q_ini:.6e}")
    print(f"    phi_ini = {phi_ini:.6f}")

    cache = {}

    # Find root bracket
    x1, x2 = find_V0_bracket(
        phi_ini,
        Q_ini,
        cache
    )

    # If an exact root was found
    if x1 == x2:

        logV0_best = x1

    else:

        # Solve As(V0) = As_target
        logV0_best = brentq(
            normalization_function,
            x1,
            x2,
            args=(
                phi_ini,
                Q_ini,
                cache
            ),
            xtol=XTOL,
            rtol=RTOL,
            maxiter=MAXITER
        )

    # Retrieve final normalized solution
    key = round(logV0_best, 12)

    if key in cache:

        result = cache[key]["result"]

    else:

        result = run_model(
            phi_ini,
            Q_ini,
            10.0**logV0_best
        )

    # Check normalization accuracy
    relative_error = abs(
        result["As"] - AS_TARGET
    ) / AS_TARGET

    if relative_error > 1e-4:

        raise RuntimeError(
            f"Normalization failed: relative error = "
            f"{relative_error:.6e}"
        )

    result["phi_ini"] = phi_ini
    result["Q_ini"] = Q_ini

    result["relative_As_error"] = relative_error

    return result


# ============================================================
# 16. SAVE INDIVIDUAL RESULT
# ============================================================

def save_individual_result(result, output_dir):

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    # Save scalar spectrum
    np.savetxt(
        output_dir / "ps.dat",
        np.column_stack(
            (
                result["k"],
                result["Pk"]
            )
        ),
        delimiter=",",
        header="k,P_R",
        comments=""
    )

    # Save tensor amplitude
    np.savetxt(
        output_dir / "PT_kp.dat",
        [result["PT"]]
    )

    # Save normalized parameters
    parameters = {
        key: value
        for key, value in result.items()
        if key not in ("k", "Pk")
    }

    with open(
        output_dir / "parameters.csv",
        "w",
        newline=""
    ) as f:

        writer = csv.writer(f)

        writer.writerow(
            ["parameter", "value"]
        )

        for key, value in parameters.items():

            writer.writerow(
                [key, value]
            )

    # Save background
    lib.write_Bg(
        str(
            output_dir / "bg.dat"
        ).encode("utf-8")
    )


# ============================================================
# 17. SAVE GLOBAL SCAN RESULTS
# ============================================================

def save_results(results, filename):

    if not results:
        return

    fields = [
        "Q_ini",
        "phi_ini",
        "alpha",
        "n",
        "V0",
        "Qstar",
        "phistar",
        "Tstar",
        "Npivot",
        "As",
        "ns",
        "r",
        "PT",
        "relative_As_error",
        "status"
    ]

    with open(
        filename,
        "w",
        newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=fields,
            extrasaction="ignore"
        )

        writer.writeheader()

        writer.writerows(results)


# ============================================================
# 18. MAIN PARAMETER SCAN
# ============================================================

def main():

    results = []

    total = (
        len(QINI_VALUES)
        * len(PHIINI_VALUES)
    )

    counter = 0

    for Q_ini in QINI_VALUES:

        for phi_ini in PHIINI_VALUES:

            counter += 1

            print("\n" + "=" * 70)

            print(
                f"RUN {counter}/{total}"
            )

            print(
                f"Q_ini = {Q_ini:.6e}"
            )

            print(
                f"phi_ini = {phi_ini:.6f}"
            )

            print("=" * 70)

            run_name = (
                f"alpha_{ALPHA:.3f}_"
                f"n_{N:1.f}_"
                f"Qini_{Q_ini:.4e}_"
                f"phiini_{phi_ini:.5f}"
            )

            output_dir = OUTPUT / run_name

            try:

                result = normalize_V0(
                    phi_ini,
                    Q_ini
                )

                result["status"] = "OK"

                save_individual_result(
                    result,
                    output_dir
                )

                print("\nNORMALIZED SOLUTION")

                print(
                    f"V0       = {result['V0']:.8e}"
                )

                print(
                    f"As       = {result['As']:.8e}"
                )

                print(
                    f"ns       = {result['ns']:.8f}"
                )

                print(
                    f"r        = {result['r']:.8e}"
                )

                print(
                    f"Qstar    = {result['Qstar']:.8e}"
                )

                print(
                    f"phistar  = {result['phistar']:.8e}"
                )

                print(
                    f"Npivot   = {result['Npivot']:.6f}"
                )

            except Exception as exc:

                print(f"\nFAILED: {exc}")

                traceback.print_exc()

                result = {
                    "Q_ini": Q_ini,
                    "phi_ini": phi_ini,
                    "status": "FAILED"
                }

            # Do not include arrays in global CSV
            results.append(result)

            # Save intermediate results
            save_results(
                results,
                OUTPUT / "scan_results.csv"
            )

    # ========================================================
    # FINAL SUMMARY
    # ========================================================

    successful = [
        x for x in results
        if x.get("status") == "OK"
    ]

    print("\n" + "=" * 70)

    print("SCAN FINISHED")

    print(
        f"Successful runs: {len(successful)}/{total}"
    )

    print(
        f"Results directory: {OUTPUT}"
    )

    print("=" * 70)


if __name__ == "__main__":

    main()
