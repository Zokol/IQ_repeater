# IQ_repeat - IQ Signal Recorder for HackRF One

A Python-based IQ signal recorder using HackRF One SDR via the hackrf_transfer command-line tool.

## Features

- **Wizard Mode**: Interactive calibration and recording with automatic noise floor measurement and threshold calculation
- **Quick Record Mode**: Squelch-based recording with pre-buffer to capture transmission starts
- **Signal Visualization**: Real-time terminal-based signal strength monitor with power graphs
- **Playback/Transmit**: Replay recorded IQ data through HackRF
- **Continuous Monitoring**: Automatic recording when signals are detected
- **Configurable Gains**: Separate LNA (0-40 dB) and VGA (0-62 dB) gain control
- **Metadata Generation**: Automatic metadata files with recording parameters
- **Pre-buffer**: Captures the beginning of transmissions (200ms pre-buffer)
- **Hangtime**: Configurable recording extension after signal drops

## TODO

- [x] Basic recording functionality
- [x] Signal detection based on power threshold
- [x] Metadata generation for recordings
- [x] Command-line interface for configuration
- [x] Continuous monitoring mode with automatic recording
- [x] Interactive wizard mode with calibration
- [x] Quick record mode with squelch
- [x] Real-time signal visualization
- [x] IQ playback/transmit capability
- [x] Pre-buffer for capturing transmission starts
- [x] Separate LNA/VGA gain control
- [ ] Support for multiple SDR devices
- [ ] Improved error handling and logging
- [ ] Option to save in different formats (e.g., WAV, HDF5)
- [ ] Detecting multiple transmitters based on signal strength
- [ ] Implementing wireshark-type GUI for viewing the transmission logs
- [ ] Implementing signal analysis, detecting modulation types
- [ ] Extracting payload from signals
- [ ] Implementing conversation tracking based on signal patterns and timing

## Requirements

### System Dependencies

Install hackrf tools:

**macOS (using Homebrew):**
```bash
brew install hackrf
```

**Linux (Debian/Ubuntu):**
```bash
sudo apt-get install hackrf
```

### Python Dependencies

```bash
pip install -r requirements.txt
```

## Usage

### Wizard Mode (Recommended for First-Time Setup)

Interactive mode that guides you through noise floor calibration and threshold setting:

```bash
python iq_recorder.py -f 445.1 -w
```

### Quick Record Mode

Record transmissions with a known threshold (skips calibration):

```bash
python iq_recorder.py -f 445.1 -r -t -30
```

With custom hangtime (keep recording after signal drops):

```bash
python iq_recorder.py -f 445.1 -r -t -30 --hangtime 1.0
```

### Signal Visualization

Real-time signal strength monitor with terminal-based graphs:

```bash
python iq_recorder.py -f 445.1 -v
```

### Playback/Transmit

Replay a recorded IQ file through HackRF:

```bash
python iq_recorder.py -p recordings/transmission_0001_445.100MHz_20260215_194252.raw
```

### List Available Devices

```bash
python iq_recorder.py -l
```

### Single Recording

Record 5 seconds of IQ data at 100 MHz:

```bash
python iq_recorder.py -f 100 -d 5
```

Record only if signal is above -25 dB threshold:

```bash
python iq_recorder.py -f 433.92 -t -25 -d 10
```

### Continuous Monitoring Mode

Monitor and automatically record when signals are detected:

```bash
python iq_recorder.py -f 433.92 -m -t -30 -d 5 --output-dir ./recordings
```

### Debug Mode

Run diagnostic tests to troubleshoot HackRF issues:

```bash
python iq_recorder.py -f 445.1 --debug
```

### Command Line Options

| Option | Description | Default |
|--------|-------------|---------|
| `-f, --frequency` | Center frequency in MHz | 100 |
| `-s, --sample-rate` | Sample rate in MHz | 2 |
| `-g, --gain` | RF gain in dB (sets both LNA and VGA) | 40 |
| `--lna` | LNA gain 0-40 dB in 8dB steps (overrides -g) | - |
| `--vga` | VGA gain 0-62 dB in 2dB steps (overrides -g) | - |
| `-t, --threshold` | Signal detection threshold in dB | -30 |
| `-d, --duration` | Recording duration in seconds | 5 |
| `-o, --output` | Output filename | auto-generated |
| `--output-dir` | Output directory for recordings | recordings |
| `--hangtime` | Seconds to keep recording after signal drops | 0.5 |
| `-w, --wizard` | Interactive wizard mode for calibration and recording | - |
| `-r, --record` | Quick record mode with known threshold | - |
| `-v, --visualize` | Visualize signal strength in terminal | - |
| `-p, --playback` | Playback/transmit IQ data from file | - |
| `-m, --monitor` | Enable continuous monitoring mode | - |
| `-l, --list-devices` | List available SDR devices | - |
| `--debug` | Run diagnostic debug mode | - |

## Output Format

- **IQ Data**: Raw binary file with complex64 samples (interleaved float32 I/Q)
- **Metadata**: Text file with recording parameters (frequency, sample rate, gains, duration, threshold, noise floor)

### Reading Recorded Data

```python
import numpy as np

# Load IQ data
samples = np.fromfile('recording.raw', dtype=np.complex64)

# Access I and Q components
i_samples = samples.real
q_samples = samples.imag
```

## Example: Analyze Recording with Python

```python
import numpy as np
from scipy import signal
import matplotlib.pyplot as plt

# Load data
iq_data = np.fromfile('iq_recording_433.920MHz_20260215_120000.raw', dtype=np.complex64)

# Plot spectrum
plt.psd(iq_data, NFFT=1024, Fs=2e6, Fc=433.92e6)
plt.title('Power Spectral Density')
plt.show()

# Plot spectrogram
plt.specgram(iq_data, NFFT=1024, Fs=2e6, Fc=433.92e6)
plt.title('Spectrogram')
plt.colorbar()
plt.show()
```

## License

MIT License - Copyright (c) 2026 Heikki Juva
