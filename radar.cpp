// radar_sim.cpp
// quick and dirty pulsed radar RD map sim
// - Muhammad Arslan Athar, Dec. 2025 -- Feb. 2026
//
// TODO: add STAP maybe? probably overkill for now
// TODO: clean up the CFAR params, currently just hardcoded what worked

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <string>
#include <vector>

// not using the full M_PI because windows was complaining
static const double PI = 3.14159265358979323846;
static const double C  = 299792458.0;  // m/s

// target struct - keeping it simple
struct Target {
    double range_m;
    double vel_mps;
    double rcs;
};

static bool isPow2(size_t n) {
    return n > 0 && (n & (n - 1)) == 0;
}

// hann window - looked this formula up, the n-1 in the denominator matters
static std::vector<double> hannWindow(size_t n) {
    std::vector<double> w(n, 1.0);
    if (n <= 1) return w;
    for (size_t i = 0; i < n; i++) {
        w[i] = 0.5 - 0.5 * std::cos(2.0 * PI * i / (n - 1));
    }
    return w;
}

// iterative Cooley-Tukey, in-place
// input must be power of 2, will throw otherwise
static void fft(std::vector<std::complex<double>>& x) {
    size_t n = x.size();
    if (!isPow2(n))
        throw std::runtime_error("fft: size must be power of 2");

    // bit reversal
    size_t j = 0;
    for (size_t i = 1; i < n; i++) {
        size_t bit = n >> 1;
        for (; j & bit; bit >>= 1)
            j ^= bit;
        j ^= bit;
        if (i < j) std::swap(x[i], x[j]);
    }

    for (size_t len = 2; len <= n; len <<= 1) {
        double ang = -2.0 * PI / len;
        std::complex<double> wlen(std::cos(ang), std::sin(ang));
        for (size_t i = 0; i < n; i += len) {
            std::complex<double> w(1.0, 0.0);
            size_t half = len / 2;
            for (size_t k = 0; k < half; k++) {
                auto u = x[i + k];
                auto v = x[i + k + half] * w;
                x[i + k]        = u + v;
                x[i + k + half] = u - v;
                w *= wlen;
            }
        }
    }
}

// matched filter via direct convolution (not FFT-based, I know it's slower,
// but for 64-sample pulses it doesn't matter and this is easier to debug)
static std::vector<std::complex<double>> matchedFilter(
    const std::vector<std::complex<double>>& rx,
    const std::vector<std::complex<double>>& tx)
{
    size_t n = rx.size(), m = tx.size();
    std::vector<std::complex<double>> out(n + m - 1, {0,0});
    for (size_t i = 0; i < n; i++)
        for (size_t k = 0; k < m; k++)
            out[i + (m - 1 - k)] += rx[i] * std::conj(tx[k]);
    return out;
}

// fftshift along doppler axis only
static std::vector<std::vector<double>> dopplerShift(
    const std::vector<std::vector<double>>& in)
{
    size_t R = in.size();
    if (R == 0) return in;
    size_t D = in[0].size();
    size_t half = D / 2;
    auto out = in;
    for (size_t r = 0; r < R; r++)
        for (size_t d = 0; d < D; d++)
            out[r][d] = in[r][(d + half) % D];
    return out;
}

struct Det {
    size_t r, d;
    double snr_db;
};

// CA-CFAR, 2D
// guard/train cells around CUT, average the training cells as noise estimate
// threshold_scale is kind of like SNR margin - tuned empirically (trial and error lol)
static std::vector<Det> cfar2d(
    const std::vector<std::vector<double>>& pwr,
    int gr, int gd,   // guard cells range/doppler
    int tr, int td,   // training cells range/doppler
    double tscale)
{
    int R = (int)pwr.size();
    int D = R ? (int)pwr[0].size() : 0;
    std::vector<Det> dets;

    int margin_r = tr + gr;
    int margin_d = td + gd;

    for (int r = margin_r; r < R - margin_r; r++) {
        for (int d = margin_d; d < D - margin_d; d++) {
            double noise = 0.0;
            int cnt = 0;
            for (int rr = r - margin_r; rr <= r + margin_r; rr++) {
                for (int dd = d - margin_d; dd <= d + margin_d; dd++) {
                    if (std::abs(rr - r) <= gr && std::abs(dd - d) <= gd)
                        continue;  // skip guard + CUT
                    noise += pwr[rr][dd];
                    cnt++;
                }
            }
            if (!cnt) continue;
            double thresh = (noise / cnt) * tscale;
            double cut = pwr[r][d];
            if (cut > thresh && thresh > 0.0)
                dets.push_back({(size_t)r, (size_t)d, 10.0 * std::log10(cut / thresh)});
        }
    }
    return dets;
}

static void saveCSV(const std::string& fname, const std::vector<std::vector<double>>& data) {
    std::ofstream f(fname);
    for (auto& row : data) {
        for (size_t i = 0; i < row.size(); i++) {
            f << std::setprecision(8) << row[i];
            if (i + 1 < row.size()) f << ',';
        }
        f << '\n';
    }
}

// writes a PPM heatmap, nothing fancy, just enough to eyeball the RD map
// open with GIMP or convert with ImageMagick
static void savePPM(const std::string& fname, const std::vector<std::vector<double>>& data) {
    size_t h = data.size(), w = h ? data[0].size() : 0;
    double mn =  1e99, mx = -1e99;
    for (auto& row : data)
        for (double v : row) { mn = std::min(mn, v); mx = std::max(mx, v); }
    if (!(mx > mn)) mx = mn + 1.0;

    // jet-ish colormap, nothing fancy
    auto cmap = [](double t) -> std::array<uint8_t, 3> {
        t = std::clamp(t, 0.0, 1.0);
        uint8_t r = (uint8_t)(255.0 * std::pow(t, 0.8));
        uint8_t g = (uint8_t)(255.0 * std::pow(std::max(0.0, 1.0 - std::abs(2*t - 1.0)), 1.4));
        uint8_t b = (uint8_t)(255.0 * std::pow(1.0 - t, 1.1));
        return {r, g, b};
    };

    std::ofstream f(fname, std::ios::binary);
    f << "P6\n" << w << ' ' << h << "\n255\n";
    for (size_t y = 0; y < h; y++)
        for (size_t x = 0; x < w; x++) {
            auto c = cmap((data[y][x] - mn) / (mx - mn));
            f.write((const char*)c.data(), 3);
        }
}

int main() {
    try {
        // radar params 
        double fc  = 10.0e9;          // X-band
        double lam = C / fc;
        double fs  = 2.0e6;           // sample rate
        double pri = 100e-6;          // pulse rep interval

        size_t num_pulses       = 64;
        size_t fast_time_samps  = 1024;
        size_t pulse_samps      = 64;

        if (!isPow2(num_pulses))
            throw std::runtime_error("num_pulses needs to be power of 2 for doppler FFT");

        // LFM (chirp) tx pulse
        std::vector<std::complex<double>> tx(pulse_samps);
        for (size_t n = 0; n < pulse_samps; n++) {
            double ph = PI * (double)(n * n) / (double)pulse_samps;
            tx[n] = std::polar(1.0, ph);
        }

        // test targets - based loosely on some scenarios from Mahafza ch.3
        // rcs values are relative, not calibrated
        std::vector<Target> targets = {
            {3200.0,  35.0, 1.0},   // closing fast
            {7600.0, -22.0, 0.8},   // moving away, slightly smaller
            {11800.0, 12.0, 0.6},   // far, slow
        };

        // simulate received pulses 
        // rx[pulse][sample]
        std::vector<std::vector<std::complex<double>>> rx(
            num_pulses, std::vector<std::complex<double>>(fast_time_samps, {0,0}));

        std::mt19937 rng(42);
        std::normal_distribution<double> ndist(0.0, 0.08);

        for (size_t p = 0; p < num_pulses; p++) {
            // add noise floor
            for (size_t n = 0; n < fast_time_samps; n++)
                rx[p][n] = {ndist(rng), ndist(rng)};

            for (auto& tgt : targets) {
                size_t delay = (size_t)std::round((2.0 * tgt.range_m / C) * fs);
                if (delay >= fast_time_samps) continue;

                double fd = 2.0 * tgt.vel_mps / lam;
                double t_pulse = (double)p * pri;

                for (size_t n = 0; n < pulse_samps; n++) {
                    size_t idx = delay + n;
                    if (idx >= fast_time_samps) break;
                    double t_samp = t_pulse + (double)idx / fs;
                    rx[p][idx] += tx[n] * (tgt.rcs * std::polar(1.0, 2.0 * PI * fd * t_samp));
                }
            }
        }

        // range compression (matched filter each pulse)
        std::vector<std::vector<std::complex<double>>> rc(
            num_pulses, std::vector<std::complex<double>>(fast_time_samps, {0,0}));

        for (size_t p = 0; p < num_pulses; p++) {
            auto mf = matchedFilter(rx[p], tx);
            size_t start = pulse_samps - 1;
            for (size_t n = 0; n < fast_time_samps; n++)
                rc[p][n] = mf[start + n];
        }

        // doppler processing
        // apply windows before FFT to reduce sidelobes
        auto win_slow = hannWindow(num_pulses);
        auto win_fast = hannWindow(fast_time_samps);

        // rd_power[range_bin][doppler_bin]
        std::vector<std::vector<double>> rd_pwr(
            fast_time_samps, std::vector<double>(num_pulses, 0.0));

        for (size_t r = 0; r < fast_time_samps; r++) {
            std::vector<std::complex<double>> sv(num_pulses);
            for (size_t p = 0; p < num_pulses; p++)
                sv[p] = rc[p][r] * win_slow[p] * win_fast[r];
            fft(sv);
            for (size_t d = 0; d < num_pulses; d++)
                rd_pwr[r][d] = std::norm(sv[d]);
        }

        // shift zero-doppler to center
        auto rd_shifted = dopplerShift(rd_pwr);

        // normalize and convert to dB for saving/display
        double peak = 0.0;
        for (auto& row : rd_shifted)
            for (double v : row)
                peak = std::max(peak, v);
        if (peak <= 0.0) peak = 1.0;

        auto rd_db = rd_shifted;
        for (auto& row : rd_db)
            for (double& v : row)
                v = 10.0 * std::log10(std::max(v / peak, 1e-12));

        // detection (CA-CFAR)
        // these params took some fiddling, 12x scale works ok for this noise level
        auto dets = cfar2d(rd_shifted, 1, 1, 5, 4, 12.0);

        // physical units
        double range_res = C / (2.0 * fs);
        double prf       = 1.0 / pri;
        double vel_res   = (prf / (double)num_pulses) * (lam / 2.0);

        // generate outputs
        saveCSV("range_doppler.csv", rd_db);
        savePPM("range_doppler.ppm", rd_db);

        std::ofstream det_f("detections.csv");
        det_f << "range_bin,doppler_bin,range_m,velocity_mps,snr_db\n";
        for (auto& d : dets) {
            double rm = (double)d.r * range_res;
            int dc   = (int)d.d - (int)(num_pulses / 2);
            double vm = (double)dc * vel_res;
            det_f << d.r << ',' << d.d << ','
                  << std::fixed << std::setprecision(2) << rm << ','
                  << std::fixed << std::setprecision(3) << vm << ','
                  << std::fixed << std::setprecision(2) << d.snr_db << '\n';
        }

        std::cout << "done. " << dets.size() << " detections\n";
        std::cout << "outputs: range_doppler.csv, range_doppler.ppm, detections.csv\n\n";

        size_t show = std::min<size_t>(dets.size(), 10);
        for (size_t i = 0; i < show; i++) {
            auto& d  = dets[i];
            int dc   = (int)d.d - (int)(num_pulses / 2);
            double rm = (double)d.r * range_res;
            double vm = (double)dc * vel_res;
            std::cout << "  det[" << i << "] "
                      << std::fixed << std::setprecision(1) << rm << " m, "
                      << std::fixed << std::setprecision(2) << vm << " m/s, "
                      << std::fixed << std::setprecision(2) << d.snr_db << " dB\n";
        }

    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << '\n';
        return 1;
    }
    return 0;
}