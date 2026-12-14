"""Display conventions for the receiver's recorded repeated-LTF SNR metric."""
import math

SNR_AXIS_LABEL = "Active-carrier Es/N0 estimate (dB)"
SNR_CONVENTION_TOOLTIP = (
    "Corrected two-LTF active-carrier Es/N0 on 52 subcarriers. "
    "Noise = mean(|Y1-Y2|^2)/2; signal = mean(|(Y1+Y2)/2|^2)-noise/2. "
    "Control and display pool 10 packets' linear powers; completed sweep points "
    "pool their own 100 selected packets. Not calibrated RF SINR or total distortion."
)


def finite_snr_db(value):
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return value if math.isfinite(value) else None


def per_symbol_awgn_estimate_db(repeated_ltf_db):
    """Invert R=2*gamma+1; nonpositive/invalid measured dB has no estimate.

    The stable log-domain form avoids overflow and cancellation close to
    R=1. This is a display-only approximation; recorded values are untouched.
    """
    value = finite_snr_db(repeated_ltf_db)
    if value is None or value <= 0:
        return None
    log_ratio = value * math.log(10.) / 10.
    return (value - 10.*math.log10(2.) +
            10./math.log(10.) * math.log(-math.expm1(-log_ratio)))


def snr_hover_lines(value):
    value = finite_snr_db(value)
    if value is None:
        return ["Active-carrier Es/N0: N/A"]
    return [f"Active-carrier Es/N0: {value:.2f} dB",
            f"20 MHz white-noise approx.: {value+10*math.log10(52/64):.2f} dB"]


def corrected_scan_view(scan):
    """Use complete same-point power estimates; never a smoothed display value."""
    if 'primary_active_esn0_db' not in scan:
        return scan
    values=scan.get('primary_active_esn0_db', [])
    legacy=scan.get('measured_snr_db', [])
    indices=[i for i,v in enumerate(values[:len(legacy)]) if finite_snr_db(v) is not None]
    # Do not substitute a requested or legacy SNR when corrected powers fail.
    view={key:([value[i] for i in indices] if isinstance(value,list) and
               len(value)==len(legacy) else value) for key,value in scan.items()}
    view.update(source_measured_snr_db=legacy,
                measured_snr_db=[values[i] for i in indices],
                snr_db=[values[i] for i in indices],
                axis_label='Active-carrier Es/N0 estimate (dB)',
                snr_definition='ltf_powers_v2',
                snr_unplotted_points=len(legacy)-len(indices))
    return view
