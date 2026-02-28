# Pulse-Doppler Radar Simulator (C++)

This project simulates:
- Transmit pulse
- Target reflections
- Doppler shift
- Range estimation with matched filtering
- Velocity estimation with FFT (Doppler processing)
- Windowing
- 2D CA-CFAR detection
- Range-Doppler heatmap output

## Build

```powershell
cd "[filepath]"
cmake -S . -B build
cmake --build build --config Release
```

## Run

Go to your project directory -
```powershell
cd "[filepath]"
.\build\Release\radar_sim.exe
```

## Outputs

Generated in the working directory:
- `range_doppler.csv` : normalized range-Doppler magnitude map
- `detections.csv` : CFAR detections (`range_bin, doppler_bin, range_m, velocity_mps, snr_db`)
- `range_doppler.ppm` : heatmap image (open with a PPM image viewer)

## Notes

- The velocity axis is centered around zero via FFT shift.
- The image vertical axis is range bins (top = near range).
- The image horizontal axis is Doppler/velocity bins.
