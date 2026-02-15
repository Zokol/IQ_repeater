#!/usr/bin/env python3
"""
IQ Signal Recorder using HackRF One

This script detects valid signals and records IQ data from a HackRF One SDR
using the hackrf_transfer command-line tool.
"""

import numpy as np
import subprocess
import argparse
from datetime import datetime
import os
import time
import tempfile
import signal
import shutil
import threading
import queue
import select
import sys


class ContinuousCapture:
    """
    Continuous IQ capture using hackrf_transfer streaming to a FIFO.
    This provides gap-free capture for recording transmissions.
    """

    def __init__(self, center_freq, sample_rate, lna_gain, vga_gain):
        self.center_freq = center_freq
        self.sample_rate = sample_rate
        self.lna_gain = lna_gain
        self.vga_gain = vga_gain

        self.process = None
        self.temp_file = None
        self.running = False
        self.sample_queue = queue.Queue(maxsize=100)  # Buffer up to 100 chunks
        self.reader_thread = None
        self.chunk_size = int(sample_rate * 0.1)  # 100ms chunks for processing
        self._lock = threading.Lock()

    def start(self):
        """Start continuous capture in background."""
        if self.running:
            return

        # Create a temporary file for streaming
        # We'll use a regular file and read from it continuously
        self.temp_file = tempfile.NamedTemporaryFile(suffix='.raw', delete=False)
        self.temp_file.close()

        # Start hackrf_transfer with a large number of samples (continuous capture)
        # We'll capture for a long time and stop manually
        capture_duration = 3600  # 1 hour max
        num_samples = int(self.sample_rate * capture_duration)

        cmd = [
            'hackrf_transfer',
            '-r', self.temp_file.name,
            '-f', str(self.center_freq),
            '-s', str(self.sample_rate),
            '-l', str(self.lna_gain),
            '-g', str(self.vga_gain),
            '-n', str(num_samples * 2)  # *2 for I and Q bytes
        ]

        self.process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE
        )

        self.running = True
        self.read_position = 0

        # Start reader thread
        self.reader_thread = threading.Thread(target=self._reader_loop, daemon=True)
        self.reader_thread.start()

        # Give it a moment to start capturing
        time.sleep(0.2)

    def _reader_loop(self):
        """Background thread that reads samples from the capture file."""
        bytes_per_chunk = self.chunk_size * 2  # 2 bytes per sample (I + Q)

        while self.running:
            try:
                # Check if file has new data
                if os.path.exists(self.temp_file.name):
                    file_size = os.path.getsize(self.temp_file.name)

                    if file_size > self.read_position + bytes_per_chunk:
                        # Read new chunk
                        with open(self.temp_file.name, 'rb') as f:
                            f.seek(self.read_position)
                            raw_data = f.read(bytes_per_chunk)

                        if len(raw_data) == bytes_per_chunk:
                            self.read_position += bytes_per_chunk

                            # Convert to complex samples
                            raw_array = np.frombuffer(raw_data, dtype=np.int8)
                            i_samples = raw_array[0::2].astype(np.float32) / 128.0
                            q_samples = raw_array[1::2].astype(np.float32) / 128.0
                            complex_samples = (i_samples + 1j * q_samples).astype(np.complex64)

                            # Put in queue (non-blocking, drop if full)
                            try:
                                self.sample_queue.put_nowait(complex_samples)
                            except queue.Full:
                                # Drop oldest and add new
                                try:
                                    self.sample_queue.get_nowait()
                                    self.sample_queue.put_nowait(complex_samples)
                                except:
                                    pass

                time.sleep(0.01)  # Small sleep to prevent busy waiting

            except Exception as e:
                if self.running:
                    print(f"Reader error: {e}")
                break

    def get_samples(self, timeout=0.5):
        """
        Get the next chunk of samples.

        Returns:
            numpy array of complex64 samples, or None if no data available
        """
        try:
            return self.sample_queue.get(timeout=timeout)
        except queue.Empty:
            return None

    def get_all_available(self):
        """Get all available samples in the queue."""
        samples = []
        while True:
            try:
                chunk = self.sample_queue.get_nowait()
                samples.append(chunk)
            except queue.Empty:
                break

        if samples:
            return np.concatenate(samples)
        return None

    def stop(self):
        """Stop continuous capture."""
        self.running = False

        if self.process:
            self.process.terminate()
            try:
                self.process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.process.kill()
            self.process = None

        if self.reader_thread:
            self.reader_thread.join(timeout=1)
            self.reader_thread = None

        # Cleanup temp file
        if self.temp_file and os.path.exists(self.temp_file.name):
            try:
                os.unlink(self.temp_file.name)
            except:
                pass
            self.temp_file = None

    def __del__(self):
        self.stop()


class IQRecorder:
    """Class to handle IQ signal detection and recording from HackRF One."""

    def __init__(self, center_freq=100e6, sample_rate=2e6, gain=40, bandwidth=None,
                 lna_gain=None, vga_gain=None):
        """
        Initialize the IQ Recorder.

        Args:
            center_freq: Center frequency in Hz (default: 100 MHz)
            sample_rate: Sample rate in Hz (default: 2 MHz)
            gain: RF gain in dB (default: 40) - used if lna/vga not specified
            bandwidth: Bandwidth in Hz (default: same as sample_rate)
            lna_gain: LNA gain 0-40 dB in 8 dB steps (optional)
            vga_gain: VGA gain 0-62 dB in 2 dB steps (optional)
        """
        self.center_freq = int(center_freq)
        self.sample_rate = int(sample_rate)
        self.gain = int(gain)
        self.bandwidth = int(bandwidth) if bandwidth else int(sample_rate)

        # HackRF has LNA gain and VGA gain
        # LNA gain: 0-40 dB in 8 dB steps
        # VGA gain: 0-62 dB in 2 dB steps
        if lna_gain is not None:
            self.lna_gain = int(min(40, max(0, (lna_gain // 8) * 8)))
        else:
            self.lna_gain = int(min(40, max(0, (self.gain // 8) * 8)))

        if vga_gain is not None:
            self.vga_gain = int(min(62, max(0, (vga_gain // 2) * 2)))
        else:
            self.vga_gain = int(min(62, max(0, self.gain)))

    def list_devices(self):
        """List all available HackRF devices."""
        try:
            result = subprocess.run(['hackrf_info'], capture_output=True, text=True)
            if result.returncode == 0:
                print("Found HackRF device:")
                print(result.stdout)
                return [{'info': result.stdout}]
            else:
                print(f"No HackRF device found: {result.stderr}")
                return []
        except FileNotFoundError:
            print("Error: hackrf_info not found. Please install hackrf tools:")
            print("  brew install hackrf")
            return []

    def connect(self):
        """Verify HackRF One SDR is available."""
        print("Checking HackRF One connection...")
        result = subprocess.run(['hackrf_info'], capture_output=True, text=True)
        if result.returncode != 0:
            raise RuntimeError(f"HackRF not found: {result.stderr}")

        print("HackRF One connected!")
        print(f"Sample rate: {self.sample_rate / 1e6:.3f} MHz")
        print(f"Center frequency: {self.center_freq / 1e6:.3f} MHz")
        print(f"LNA Gain: {self.lna_gain} dB, VGA Gain: {self.vga_gain} dB")

    def read_samples(self, num_samples):
        """
        Read IQ samples from the SDR.

        Args:
            num_samples: Number of samples to read

        Returns:
            numpy array of complex64 samples
        """
        # Create temporary file for capture
        with tempfile.NamedTemporaryFile(suffix='.raw', delete=False) as tmp:
            tmp_path = tmp.name

        try:
            # Build hackrf_transfer command
            cmd = [
                'hackrf_transfer',
                '-r', tmp_path,
                '-f', str(self.center_freq),
                '-s', str(self.sample_rate),
                '-l', str(self.lna_gain),
                '-g', str(self.vga_gain),
                '-n', str(num_samples * 2)  # *2 because I and Q are separate bytes
            ]

            # Run capture
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)

            if result.returncode != 0 and "hackrf_stop_rx" not in result.stderr:
                print(f"Warning: {result.stderr}")

            # Read captured data
            if os.path.exists(tmp_path) and os.path.getsize(tmp_path) > 0:
                # HackRF outputs SIGNED 8-bit I/Q samples (-128 to 127, centered at 0)
                raw_data = np.fromfile(tmp_path, dtype=np.int8)

                # Store raw data for saturation detection (as uint8 for compatibility)
                self._last_raw_data = raw_data.view(np.uint8)

                # Convert to complex float (-1.0 to 1.0 range)
                # Data is already centered at 0, just normalize
                i_samples = raw_data[0::2].astype(np.float32) / 128.0
                q_samples = raw_data[1::2].astype(np.float32) / 128.0
                complex_samples = (i_samples + 1j * q_samples).astype(np.complex64)

                return complex_samples[:num_samples]

            return np.array([], dtype=np.complex64)

        finally:
            # Cleanup temp file
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)

    def check_saturation(self):
        """
        Check if the last captured samples show ADC saturation/clipping.

        Returns:
            Tuple of (saturation_percent, is_saturated)
        """
        if not hasattr(self, '_last_raw_data') or len(self._last_raw_data) == 0:
            return 0.0, False

        # Convert back to signed for proper analysis
        signed_data = self._last_raw_data.view(np.int8)

        # Check for samples at extreme values - indicates clipping
        # HackRF 8-bit signed: -128 to 127, centered at 0
        # Clipping occurs when samples hit the rails
        clipped_low = np.sum(signed_data <= -120)
        clipped_high = np.sum(signed_data >= 120)
        saturated_samples = clipped_low + clipped_high
        total_samples = len(signed_data)
        saturation_percent = (saturated_samples / total_samples) * 100

        # Consider it saturated if more than 1% of samples are clipped
        is_saturated = saturation_percent > 1.0

        return saturation_percent, is_saturated

    def get_sample_stats(self):
        """
        Get statistics about the last captured raw samples for debugging.

        Returns:
            Dictionary with sample statistics
        """
        if not hasattr(self, '_last_raw_data') or len(self._last_raw_data) == 0:
            return {}

        # Convert to signed for proper stats
        signed_data = self._last_raw_data.view(np.int8)
        return {
            'min': int(np.min(signed_data)),
            'max': int(np.max(signed_data)),
            'mean': float(np.mean(signed_data)),
            'std': float(np.std(signed_data)),
            'count': len(signed_data)
        }

    def calculate_power(self, samples):
        """
        Calculate the average power of IQ samples in dB.

        Args:
            samples: numpy array of complex samples

        Returns:
            Power in dB
        """
        if len(samples) == 0:
            return -np.inf
        power = np.mean(np.abs(samples) ** 2)
        if power > 0:
            return 10 * np.log10(power)
        return -np.inf

    def detect_signal(self, threshold_db=-30, duration=0.1):
        """
        Detect if a valid signal is present above the threshold.

        Args:
            threshold_db: Power threshold in dB (default: -30 dB)
            duration: Detection duration in seconds (default: 0.1s)

        Returns:
            Tuple of (signal_detected: bool, power_db: float)
        """
        num_samples = int(self.sample_rate * duration)
        samples = self.read_samples(num_samples)
        power_db = self.calculate_power(samples)

        return power_db > threshold_db, power_db

    def record_iq(self, duration, output_file=None, threshold_db=None):
        """
        Record IQ data to a file.

        Args:
            duration: Recording duration in seconds
            output_file: Output filename (default: auto-generated with timestamp)
            threshold_db: Optional threshold - only record if signal above this level

        Returns:
            Path to the saved file, or None if no signal detected
        """
        # Check for signal if threshold specified
        if threshold_db is not None:
            signal_detected, power_db = self.detect_signal(threshold_db)
            if not signal_detected:
                print(f"No signal detected (power: {power_db:.1f} dB, threshold: {threshold_db} dB)")
                return None
            print(f"Signal detected! Power: {power_db:.1f} dB")

        # Generate output filename if not specified
        if output_file is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            freq_mhz = self.center_freq / 1e6
            output_file = f"iq_recording_{freq_mhz:.3f}MHz_{timestamp}.raw"

        print(f"Recording {duration} seconds of IQ data...")

        num_samples = int(self.sample_rate * duration)
        samples = self.read_samples(num_samples)

        # Save to file
        samples.tofile(output_file)

        file_size = os.path.getsize(output_file)
        print(f"Saved {len(samples)} samples ({file_size / 1024 / 1024:.2f} MB) to {output_file}")

        # Also save metadata
        metadata_file = output_file.replace('.raw', '_metadata.txt')
        with open(metadata_file, 'w') as f:
            f.write(f"Center Frequency: {self.center_freq} Hz\n")
            f.write(f"Sample Rate: {self.sample_rate} Hz\n")
            f.write(f"LNA Gain: {self.lna_gain} dB\n")
            f.write(f"VGA Gain: {self.vga_gain} dB\n")
            f.write(f"Bandwidth: {self.bandwidth} Hz\n")
            f.write(f"Duration: {duration} seconds\n")
            f.write(f"Samples: {len(samples)}\n")
            f.write(f"Format: complex64 (interleaved float32 I/Q)\n")
            f.write(f"Timestamp: {datetime.now().isoformat()}\n")
        print(f"Metadata saved to {metadata_file}")

        return output_file

    def continuous_monitor(self, threshold_db=-30, record_duration=5,
                           check_interval=0.5, output_dir="."):
        """
        Continuously monitor for signals and record when detected.

        Args:
            threshold_db: Power threshold for signal detection
            record_duration: How long to record when signal detected (seconds)
            check_interval: How often to check for signals (seconds)
            output_dir: Directory to save recordings
        """
        print(f"Starting continuous monitoring at {self.center_freq/1e6:.3f} MHz")
        print(f"Threshold: {threshold_db} dB, Record duration: {record_duration}s")
        print("Press Ctrl+C to stop\n")

        os.makedirs(output_dir, exist_ok=True)
        recording_count = 0

        try:
            while True:
                signal_detected, power_db = self.detect_signal(threshold_db, check_interval)

                if signal_detected:
                    print(f"\n[{datetime.now().strftime('%H:%M:%S')}] Signal detected! Power: {power_db:.1f} dB")

                    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                    freq_mhz = self.center_freq / 1e6
                    output_file = os.path.join(output_dir,
                                               f"iq_recording_{freq_mhz:.3f}MHz_{timestamp}.raw")

                    self.record_iq(record_duration, output_file)
                    recording_count += 1
                    print(f"Total recordings: {recording_count}\n")
                else:
                    # Print status indicator
                    print(f"\r[{datetime.now().strftime('%H:%M:%S')}] Monitoring... "
                          f"Power: {power_db:.1f} dB", end="", flush=True)

        except KeyboardInterrupt:
            print(f"\n\nMonitoring stopped. Total recordings: {recording_count}")

    def close(self):
        """Close the SDR connection and cleanup."""
        print("HackRF session ended")

    def run_debug(self):
        """
        Run diagnostic tests to debug HackRF data capture issues.
        """
        print("=" * 60)
        print("HackRF DEBUG MODE")
        print("=" * 60)
        print(f"Center Frequency: {self.center_freq / 1e6:.3f} MHz")
        print(f"Sample Rate: {self.sample_rate / 1e6:.3f} MHz")
        print(f"LNA Gain: {self.lna_gain} dB")
        print(f"VGA Gain: {self.vga_gain} dB")
        print("=" * 60)

        # Test 1: Capture raw data and analyze
        print("\n[TEST 1] Capturing 100,000 samples...")
        num_samples = 100000

        # Create temporary file for capture
        with tempfile.NamedTemporaryFile(suffix='.raw', delete=False) as tmp:
            tmp_path = tmp.name

        cmd = [
            'hackrf_transfer',
            '-r', tmp_path,
            '-f', str(self.center_freq),
            '-s', str(self.sample_rate),
            '-l', str(self.lna_gain),
            '-g', str(self.vga_gain),
            '-n', str(num_samples * 2)
        ]

        print(f"Command: {' '.join(cmd)}")
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)

        print(f"\nSTDOUT:\n{result.stdout}")
        print(f"\nSTDERR:\n{result.stderr}")
        print(f"Return code: {result.returncode}")

        # Analyze the raw file
        print("\n[TEST 2] Analyzing raw capture file...")
        if os.path.exists(tmp_path):
            file_size = os.path.getsize(tmp_path)
            print(f"File size: {file_size} bytes")
            print(f"Expected: {num_samples * 2} bytes")

            # Read raw data as SIGNED 8-bit (HackRF outputs signed samples centered at 0)
            raw_data = np.fromfile(tmp_path, dtype=np.int8)
            print(f"Loaded {len(raw_data)} bytes as int8 (signed)")

            # Basic statistics
            print("\n[TEST 3] Raw data statistics (int8 signed):")
            print(f"  Min value: {np.min(raw_data)}")
            print(f"  Max value: {np.max(raw_data)}")
            print(f"  Mean: {np.mean(raw_data):.2f}")
            print(f"  Std dev: {np.std(raw_data):.2f}")
            print(f"  Median: {np.median(raw_data):.2f}")

            # Value distribution
            print("\n[TEST 4] Value distribution:")
            unique, counts = np.unique(raw_data, return_counts=True)
            print(f"  Unique values: {len(unique)}")

            # Show top 10 most common values
            sorted_idx = np.argsort(counts)[::-1]
            print("  Top 10 most common values:")
            for i in range(min(10, len(unique))):
                idx = sorted_idx[i]
                pct = counts[idx] / len(raw_data) * 100
                print(f"    Value {unique[idx]:4d}: {counts[idx]:6d} times ({pct:.1f}%)")

            # Check for extreme values (clipping detection for signed data)
            print("\n[TEST 5] Extreme value analysis (clipping detection):")
            clipped_low = np.sum(raw_data <= -120)
            clipped_high = np.sum(raw_data >= 120)
            near_zero = np.sum((raw_data >= -10) & (raw_data <= 10))

            print(f"  Samples <= -120 (clipped low): {clipped_low} ({clipped_low/len(raw_data)*100:.2f}%)")
            print(f"  Samples >= 120 (clipped high): {clipped_high} ({clipped_high/len(raw_data)*100:.2f}%)")
            print(f"  Samples near 0 (-10 to 10): {near_zero} ({near_zero/len(raw_data)*100:.2f}%)")

            # Separate I and Q
            print("\n[TEST 6] I/Q channel analysis:")
            i_raw = raw_data[0::2]
            q_raw = raw_data[1::2]

            print(f"  I channel - Min: {np.min(i_raw)}, Max: {np.max(i_raw)}, Mean: {np.mean(i_raw):.2f}, Std: {np.std(i_raw):.2f}")
            print(f"  Q channel - Min: {np.min(q_raw)}, Max: {np.max(q_raw)}, Mean: {np.mean(q_raw):.2f}, Std: {np.std(q_raw):.2f}")

            # Show first 50 raw bytes
            print("\n[TEST 7] First 50 raw bytes (signed int8):")
            print(f"  {list(raw_data[:50])}")

            # Convert to complex and calculate power (signed data, just divide by 128)
            print("\n[TEST 8] Complex conversion and power:")
            i_float = i_raw.astype(np.float32) / 128.0
            q_float = q_raw.astype(np.float32) / 128.0
            complex_samples = i_float + 1j * q_float

            print(f"  I float - Min: {np.min(i_float):.4f}, Max: {np.max(i_float):.4f}, Mean: {np.mean(i_float):.4f}")
            print(f"  Q float - Min: {np.min(q_float):.4f}, Max: {np.max(q_float):.4f}, Mean: {np.mean(q_float):.4f}")

            power = np.mean(np.abs(complex_samples) ** 2)
            power_db = 10 * np.log10(power) if power > 0 else -np.inf
            print(f"  Average power: {power:.6f}")
            print(f"  Power in dB: {power_db:.2f}")

            # Cleanup
            os.unlink(tmp_path)
        else:
            print("ERROR: Capture file not created!")

        print("\n" + "=" * 60)
        print("DEBUG COMPLETE")
        print("=" * 60)

    def visualize_signal(self, duration=60, update_interval=0.1, history_length=50):
        """
        Display a real-time signal strength visualization in the terminal.

        Args:
            duration: How long to run visualization in seconds (default: 60, 0=infinite)
            update_interval: How often to update the display in seconds (default: 0.1)
            history_length: Number of historical readings to show (default: 50)
        """
        print(f"Signal Strength Visualization at {self.center_freq/1e6:.3f} MHz")
        print(f"Sample rate: {self.sample_rate/1e6:.3f} MHz")
        print("Press Ctrl+C to stop\n")

        # Get terminal width
        term_width = shutil.get_terminal_size().columns
        graph_width = min(term_width - 20, history_length)  # Leave room for labels

        # Total inner width (between the box borders)
        inner_width = graph_width + 12  # 10 for "  -60.0 dB │" + 2 padding

        # Power history for scrolling graph
        power_history = []

        # Track min/max for auto-scaling
        min_power = -60
        max_power = 0

        start_time = time.time()

        try:
            while True:
                # Check duration limit
                if duration > 0 and (time.time() - start_time) > duration:
                    break

                # Read samples and calculate power
                num_samples = int(self.sample_rate * update_interval)
                samples = self.read_samples(num_samples)
                power_db = self.calculate_power(samples)

                # Check for saturation and get sample stats
                sat_percent, is_saturated = self.check_saturation()
                stats = self.get_sample_stats()

                # Update history
                power_history.append(power_db)
                if len(power_history) > graph_width:
                    power_history.pop(0)

                # Update auto-scale (with some padding)
                if power_db != -np.inf:
                    min_power = min(min_power, power_db - 5)
                    max_power = max(max_power, power_db + 5)

                # Clear screen and move cursor to top
                print("\033[2J\033[H", end="")

                # Helper function to create padded row
                def make_row(content):
                    return f"║ {content:<{inner_width}}║"

                # Header
                print(f"╔{'═' * (inner_width + 2)}╗")
                print(make_row(f"Signal Strength Monitor - {self.center_freq/1e6:.3f} MHz"))
                print(make_row(f"LNA: {self.lna_gain} dB │ VGA: {self.vga_gain} dB"))
                print(f"╠{'═' * (inner_width + 2)}╣")

                # Current power display with saturation warning
                if power_db == -np.inf:
                    power_str = "  -∞  "
                else:
                    power_str = f"{power_db:6.1f}"

                # Show raw sample stats for debugging
                if stats:
                    raw_info = f"Raw: min={stats['min']} max={stats['max']} mean={stats['mean']:.0f} std={stats['std']:.1f}"
                    print(make_row(raw_info))

                if is_saturated:
                    sat_warning = f"⚠️  CLIPPING ({sat_percent:.1f}%) - REDUCE GAIN!"
                    print(make_row(f"Power: {power_str} dB │ {sat_warning}"))
                else:
                    print(make_row(f"Power: {power_str} dB │ Clip: {sat_percent:.1f}%"))
                print(f"╠{'═' * (inner_width + 2)}╣")

                # Draw the graph (10 rows)
                graph_height = 10
                for row in range(graph_height):
                    # Calculate the dB value for this row
                    row_db = max_power - (row * (max_power - min_power) / (graph_height - 1))

                    # Build the row
                    line = ""
                    for i, pwr in enumerate(power_history):
                        if pwr == -np.inf:
                            line += " "
                        else:
                            # Normalize power to graph height
                            normalized = (pwr - min_power) / (max_power - min_power) if max_power != min_power else 0
                            bar_height = int(normalized * (graph_height - 1))
                            graph_row = graph_height - 1 - row

                            if bar_height >= graph_row:
                                # Color based on signal strength
                                if pwr > -20:
                                    line += "█"  # Strong signal
                                elif pwr > -35:
                                    line += "▓"  # Medium signal
                                elif pwr > -50:
                                    line += "▒"  # Weak signal
                                else:
                                    line += "░"  # Very weak
                            else:
                                line += " "

                    # Pad line to graph width and create proper row
                    line = line.ljust(graph_width)
                    graph_row_content = f"{row_db:6.1f} dB │{line}"
                    print(make_row(graph_row_content))

                # X-axis
                print(make_row(f"{'─' * 9}┼{'─' * graph_width}"))
                print(make_row(f"         └{'─' * graph_width}"))

                # Legend and stats
                print(f"╠{'═' * (inner_width + 2)}╣")
                print(make_row("█ Strong (>-20dB)  ▓ Medium (>-35dB)  ▒ Weak (>-50dB)"))
                print(f"╠{'═' * (inner_width + 2)}╣")

                # Statistics
                valid_powers = []
                if power_history:
                    valid_powers = [p for p in power_history if p != -np.inf]
                    if valid_powers:
                        avg_power = np.mean(valid_powers)
                        peak_power = np.max(valid_powers)
                        min_pwr = np.min(valid_powers)
                        print(make_row(f"Avg: {avg_power:6.1f} dB │ Peak: {peak_power:6.1f} dB │ Min: {min_pwr:6.1f} dB"))
                    else:
                        print(make_row("No valid signal detected"))

                print(f"╠{'═' * (inner_width + 2)}╣")
                print(make_row("Suggested thresholds based on current noise floor:"))

                if valid_powers:
                    noise_floor = np.percentile(valid_powers, 10) if len(valid_powers) > 10 else min(valid_powers)
                    suggested = [noise_floor + 5, noise_floor + 10, noise_floor + 15]
                    print(make_row(f"  Conservative: {suggested[2]:.0f} dB │ Medium: {suggested[1]:.0f} dB │ Sensitive: {suggested[0]:.0f} dB"))
                else:
                    print(make_row("  (waiting for data...)"))

                print(f"╚{'═' * (inner_width + 2)}╝")

                # Helpful message based on raw stats
                # Note: HackRF uses SIGNED 8-bit samples centered at 0, so mean should be near 0
                if stats:
                    if stats['mean'] < -20 or stats['mean'] > 20:
                        print(f"\n⚠️  DC offset detected (mean should be ~0 for signed data, got {stats['mean']:.0f})")
                    elif stats['std'] < 5:
                        print(f"\n⚠️  Very low signal variance - check antenna connection")
                    elif is_saturated:
                        print(f"\n⚠️  ADC clipping! Try: --lna 0 --vga {max(0, self.vga_gain - 10)}")
                    else:
                        print("\nPress Ctrl+C to stop")
                else:
                    print("\nPress Ctrl+C to stop")

                time.sleep(0.05)  # Small delay to prevent excessive CPU usage

        except KeyboardInterrupt:
            print("\n\nVisualization stopped.")
            if power_history:
                valid_powers = [p for p in power_history if p != -np.inf]
                if valid_powers:
                    print(f"\nSession Statistics:")
                    print(f"  Average Power: {np.mean(valid_powers):.1f} dB")
                    print(f"  Peak Power:    {np.max(valid_powers):.1f} dB")
                    print(f"  Min Power:     {np.min(valid_powers):.1f} dB")
                    noise_floor = np.percentile(valid_powers, 10) if len(valid_powers) > 10 else min(valid_powers)
                    print(f"\nRecommended threshold: {noise_floor + 10:.0f} dB")

    def playback_iq(self, input_file, center_freq=None, sample_rate=None):
        """
        Transmit IQ data from a file through the HackRF.

        Args:
            input_file: Path to the raw IQ file (complex64 format)
            center_freq: Center frequency in Hz (default: use recorder's setting)
            sample_rate: Sample rate in Hz (default: use recorder's setting)

        Returns:
            True if successful, False otherwise
        """
        if not os.path.exists(input_file):
            print(f"Error: File not found: {input_file}")
            return False

        freq = center_freq if center_freq else self.center_freq
        rate = sample_rate if sample_rate else self.sample_rate

        # Check for metadata file
        metadata_file = input_file.replace('.raw', '_metadata.txt')
        if os.path.exists(metadata_file) and (center_freq is None or sample_rate is None):
            print(f"Reading metadata from {metadata_file}")
            with open(metadata_file, 'r') as f:
                for line in f:
                    if line.startswith('Center Frequency:') and center_freq is None:
                        freq = int(line.split(':')[1].strip().split()[0])
                    elif line.startswith('Sample Rate:') and sample_rate is None:
                        rate = int(line.split(':')[1].strip().split()[0])

        # Load the complex64 data and convert to int8 for HackRF
        print(f"Loading IQ data from {input_file}...")
        samples = np.fromfile(input_file, dtype=np.complex64)

        print(f"Loaded {len(samples)} samples")
        print(f"Duration: {len(samples) / rate:.2f} seconds")

        # Convert complex64 to interleaved SIGNED 8-bit (HackRF format)
        # HackRF expects signed 8-bit samples centered at 0 (-128 to 127)
        # Our complex64 data is normalized to -1.0 to 1.0 range
        i_samples = (samples.real * 127.0).clip(-128, 127).astype(np.int8)
        q_samples = (samples.imag * 127.0).clip(-128, 127).astype(np.int8)

        # Interleave I and Q
        interleaved = np.empty(len(samples) * 2, dtype=np.int8)
        interleaved[0::2] = i_samples
        interleaved[1::2] = q_samples

        # Create temp file for transmission
        with tempfile.NamedTemporaryFile(suffix='.raw', delete=False) as tmp:
            tmp_path = tmp.name
            interleaved.tofile(tmp_path)

        try:
            print(f"Transmitting at {freq/1e6:.3f} MHz, sample rate {rate/1e6:.3f} MHz")
            print(f"Transmitting {len(samples)} samples ({len(samples)/rate:.2f} seconds)...")

            # HackRF TX gain: 0-47 dB
            tx_gain = min(47, max(0, self.gain))

            cmd = [
                'hackrf_transfer',
                '-t', tmp_path,
                '-f', str(int(freq)),
                '-s', str(int(rate)),
                '-x', str(tx_gain),
                '-a', '1'  # Enable RF amplifier
            ]

            print(f"Command: {' '.join(cmd)}")
            result = subprocess.run(cmd, capture_output=True, text=True)

            if result.returncode != 0:
                print(f"Transmission error: {result.stderr}")
                return False

            print("Transmission complete!")
            return True

        finally:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)

    def wizard_mode(self, output_dir="recordings"):
        """
        Interactive wizard mode for calibrating and recording transmissions.

        Args:
            output_dir: Directory to save recordings
        """
        os.makedirs(output_dir, exist_ok=True)

        # Get terminal width for consistent display
        term_width = min(shutil.get_terminal_size().columns, 80)
        inner_width = term_width - 4  # Account for box borders

        def make_row(content):
            """Create a padded row for the UI box."""
            return f"║ {content:<{inner_width}}║"

        def draw_header(step_num, step_name, instructions):
            """Draw a step header with instructions."""
            print("\033[2J\033[H", end="")  # Clear screen
            print(f"╔{'═' * (inner_width + 2)}╗")
            print(make_row(f"IQ RECORDER WIZARD - {self.center_freq / 1e6:.3f} MHz"))
            print(make_row(f"LNA: {self.lna_gain} dB │ VGA: {self.vga_gain} dB"))
            print(f"╠{'═' * (inner_width + 2)}╣")
            print(make_row(f"STEP {step_num}: {step_name}"))
            print(f"╠{'═' * (inner_width + 2)}╣")
            for line in instructions:
                print(make_row(line))
            print(f"╠{'═' * (inner_width + 2)}╣")

        def draw_power_bar(power_db, label="Power", threshold=None):
            """Draw a power bar visualization."""
            # Scale: -60 dB to 0 dB
            bar_width = inner_width - 25
            min_db, max_db = -60, 0

            if power_db == -np.inf:
                filled = 0
            else:
                normalized = (power_db - min_db) / (max_db - min_db)
                filled = int(max(0, min(1, normalized)) * bar_width)

            bar = "█" * filled + "░" * (bar_width - filled)

            if power_db == -np.inf:
                power_str = "  -∞  "
            else:
                power_str = f"{power_db:6.1f}"

            # Add threshold marker if provided
            if threshold is not None:
                thresh_pos = int(((threshold - min_db) / (max_db - min_db)) * bar_width)
                thresh_pos = max(0, min(bar_width - 1, thresh_pos))
                bar_list = list(bar)
                if 0 <= thresh_pos < len(bar_list):
                    bar_list[thresh_pos] = "│"
                bar = "".join(bar_list)

            print(make_row(f"{label}: {power_str} dB [{bar}]"))

        def draw_footer(message=""):
            """Draw the footer of the UI box."""
            print(f"╠{'═' * (inner_width + 2)}╣")
            if message:
                print(make_row(message))
            print(f"╚{'═' * (inner_width + 2)}╝")

        # ═══════════════════════════════════════════════════════════════
        # STEP 1: NOISE FLOOR CALIBRATION
        # ═══════════════════════════════════════════════════════════════
        step1_instructions = [
            "",
            "📡 Please ensure NO transmissions are active on the frequency.",
            "",
            "   The system will measure the background noise level.",
            "   This helps determine the optimal squelch threshold.",
            "",
        ]

        draw_header(1, "NOISE FLOOR CALIBRATION", step1_instructions)
        draw_power_bar(-60, "Current")
        draw_footer("Press ENTER when ready to measure noise floor...")
        input()

        # Measure noise floor with live visualization
        noise_readings = []
        for i in range(50):  # 50 readings over ~5 seconds
            samples = self.read_samples(int(self.sample_rate * 0.1))
            power = self.calculate_power(samples)
            if power != -np.inf:
                noise_readings.append(power)

            # Update display
            draw_header(1, "NOISE FLOOR CALIBRATION", [
                "",
                "📡 Measuring noise floor... DO NOT TRANSMIT!",
                "",
                f"   Progress: {'█' * (i // 2)}{'░' * (25 - i // 2)} {(i + 1) * 2}%",
                f"   Readings: {len(noise_readings)}",
                "",
            ])
            if noise_readings:
                draw_power_bar(power, "Current")
                draw_power_bar(np.mean(noise_readings), "Average")
            else:
                draw_power_bar(power, "Current")
            draw_footer("Measuring... please wait")

        if not noise_readings:
            print("\n❌ Error: Could not measure noise floor. Check HackRF connection.")
            return

        noise_floor = np.mean(noise_readings)
        noise_std = np.std(noise_readings)
        noise_max = np.max(noise_readings)

        # Show noise floor results
        draw_header(1, "NOISE FLOOR CALIBRATION - COMPLETE", [
            "",
            "✅ Noise floor measurement complete!",
            "",
            f"   Average: {noise_floor:.1f} dB",
            f"   Std Dev: {noise_std:.1f} dB",
            f"   Maximum: {noise_max:.1f} dB",
            "",
        ])
        draw_power_bar(noise_floor, "Noise Floor")
        draw_footer("Press ENTER to continue to signal calibration...")
        input()

        # ═══════════════════════════════════════════════════════════════
        # STEP 2: SIGNAL STRENGTH CALIBRATION
        # ═══════════════════════════════════════════════════════════════
        step2_instructions = [
            "",
            "📻 Please transmit a SAMPLE signal on the frequency.",
            "",
            "   1. Press ENTER below",
            "   2. Immediately START transmitting",
            "   3. Hold transmission for at least 3 seconds",
            "",
        ]

        draw_header(2, "SIGNAL STRENGTH CALIBRATION", step2_instructions)
        draw_power_bar(noise_floor, "Noise Floor")
        draw_footer("Press ENTER, then START transmitting...")
        input()

        # Measure signal strength with live visualization
        signal_readings = []
        for i in range(30):  # 30 readings over ~3 seconds
            samples = self.read_samples(int(self.sample_rate * 0.1))
            power = self.calculate_power(samples)
            if power != -np.inf:
                signal_readings.append(power)

            # Update display
            draw_header(2, "SIGNAL STRENGTH CALIBRATION", [
                "",
                "📻 Measuring signal... KEEP TRANSMITTING!",
                "",
                f"   Progress: {'█' * (i // 1)}{'░' * (30 - i)}  {((i + 1) * 100) // 30}%",
                f"   Readings: {len(signal_readings)}",
                "",
            ])
            draw_power_bar(noise_floor, "Noise", threshold=noise_max + 3)
            draw_power_bar(power, "Signal")
            if signal_readings:
                snr = np.mean(signal_readings) - noise_floor
                print(make_row(f"SNR: {snr:.1f} dB"))
            draw_footer("Keep transmitting...")

        if not signal_readings:
            print("\n❌ Error: Could not measure signal. Check transmission.")
            return

        signal_avg = np.mean(signal_readings)
        signal_max = np.max(signal_readings)
        signal_min = np.min(signal_readings)

        # Show signal results
        draw_header(2, "SIGNAL STRENGTH CALIBRATION - COMPLETE", [
            "",
            "✅ Signal measurement complete! You can stop transmitting.",
            "",
            f"   Average: {signal_avg:.1f} dB",
            f"   Maximum: {signal_max:.1f} dB",
            f"   Minimum: {signal_min:.1f} dB",
            "",
        ])
        draw_power_bar(noise_floor, "Noise")
        draw_power_bar(signal_avg, "Signal")
        draw_footer("Press ENTER to continue to squelch calculation...")
        input()

        # ═══════════════════════════════════════════════════════════════
        # STEP 3: SQUELCH CALCULATION
        # ═══════════════════════════════════════════════════════════════
        snr = signal_avg - noise_floor

        # Filter signal readings to only include those clearly above noise
        # This removes any noise readings captured before/after transmission
        signal_threshold_for_filtering = noise_max + 3  # Must be at least 3dB above noise max
        valid_signal_readings = [s for s in signal_readings if s > signal_threshold_for_filtering]

        if valid_signal_readings:
            signal_min_valid = np.min(valid_signal_readings)
            signal_avg_valid = np.mean(valid_signal_readings)
        else:
            # Fallback if no readings above threshold (shouldn't happen with good signal)
            signal_min_valid = signal_min
            signal_avg_valid = signal_avg

        # Calculate threshold - should be between noise_max and signal_min
        # Use the midpoint between noise_max+margin and signal_min-margin
        noise_ceiling = noise_max + 3   # 3dB above max noise
        signal_floor = signal_min_valid - 3   # 3dB below min valid signal

        # Set threshold at midpoint between noise ceiling and signal floor
        if signal_floor > noise_ceiling:
            threshold = (noise_ceiling + signal_floor) / 2
        else:
            # If there's not enough margin, use noise_max + 3dB (safer)
            threshold = noise_ceiling

        step3_instructions = [
            "",
            "🎚️  Calculating optimal squelch threshold...",
            "",
            f"   Noise Floor:  {noise_floor:.1f} dB (max: {noise_max:.1f} dB)",
            f"   Signal Level: {signal_avg_valid:.1f} dB (min: {signal_min_valid:.1f} dB)",
            f"   SNR:          {snr:.1f} dB",
            "",
        ]

        draw_header(3, "SQUELCH CALCULATION", step3_instructions)
        draw_power_bar(noise_max, "Noise Max", threshold=threshold)
        draw_power_bar(threshold, "Threshold")
        draw_power_bar(signal_min_valid, "Signal Min", threshold=threshold)

        if snr < 6:
            print(make_row(""))
            print(make_row("⚠️  Warning: SNR is very low (<6 dB)!"))
            print(make_row("   Consider: more gain, better antenna, closer distance"))

        print(f"╠{'═' * (inner_width + 2)}╣")
        print(make_row(f"✅ Calculated Squelch Threshold: {threshold:.1f} dB"))
        print(make_row(f"   (midpoint between noise max +3dB and signal min -3dB)"))
        draw_footer("Press ENTER to continue...")
        input()

        # ═══════════════════════════════════════════════════════════════
        # STEP 4: READY FOR RECORDING
        # ═══════════════════════════════════════════════════════════════
        step4_instructions = [
            "",
            "✅ System is calibrated and ready!",
            "",
            f"   📁 Output directory: {output_dir}/",
            f"   📡 Frequency: {self.center_freq / 1e6:.3f} MHz",
            f"   🎚️  Squelch: {threshold:.1f} dB",
            "",
            "   • Recording starts when signal > threshold",
            "   • Recording stops when signal < threshold",
            "   • Each transmission saved to separate file",
            "",
        ]

        draw_header(4, "READY FOR RECORDING", step4_instructions)
        draw_power_bar(noise_floor, "Noise", threshold=threshold)
        draw_power_bar(threshold, "Threshold")
        draw_power_bar(signal_min, "Min Signal", threshold=threshold)
        draw_footer("Press ENTER to start recording, Ctrl+C to quit...")
        input()

        # ═══════════════════════════════════════════════════════════════
        # STEP 5: RECORDING MODE - CONTINUOUS CAPTURE
        # ═══════════════════════════════════════════════════════════════
        recording_count = 0
        is_recording = False
        current_samples = []
        current_start_time = None
        last_signal_time = None
        hangtime = 0.5  # seconds to keep recording after signal drops

        # Use a ring buffer approach with continuous capture
        # Capture longer chunks to reduce overhead and ensure no gaps
        chunk_duration = 0.25  # 250ms chunks for continuous recording
        num_samples_per_chunk = int(self.sample_rate * chunk_duration)

        # Pre-buffer to capture the beginning of transmissions
        pre_buffer_chunks = 2  # Keep 2 chunks (500ms) of pre-buffer
        pre_buffer = []

        # Start continuous capture in background
        continuous_capture = ContinuousCapture(
            center_freq=self.center_freq,
            sample_rate=self.sample_rate,
            lna_gain=self.lna_gain,
            vga_gain=self.vga_gain
        )
        continuous_capture.start()

        try:
            while True:
                # Capture a chunk of samples - this is continuous, no gaps
                samples = continuous_capture.get_samples(timeout=0.5)

                if samples is not None:
                    power_db = self.calculate_power(samples)

                    current_time = time.time()
                    signal_present = power_db > threshold  # Fixed: was threshold_db

                    if signal_present:
                        last_signal_time = current_time

                    # Determine if we should be recording (with hangtime)
                    should_record = signal_present or (
                        last_signal_time is not None and
                        (current_time - last_signal_time) < hangtime
                    )

                    # Manage pre-buffer when not recording
                    if not is_recording:
                        pre_buffer.append(samples)
                        if len(pre_buffer) > pre_buffer_chunks:
                            pre_buffer.pop(0)

                    # Update display
                    if is_recording:
                        duration = current_time - current_start_time.timestamp()
                        status_icon = "🔴" if signal_present else "🟡"
                        rec_status = f"Recording: {duration:.1f}s"
                    else:
                        status_icon = "⏳"
                        rec_status = "Waiting for signal..."

                    step5_instructions = [
                        "",
                        f"   {status_icon} {rec_status}",
                        f"   📊 Total recordings: {recording_count}",
                        "",
                        "   Transmit to start recording.",
                        "   Press Ctrl+C to stop and exit.",
                        "",
                    ]

                    draw_header(5, "RECORDING MODE ACTIVE", step5_instructions)
                    draw_power_bar(noise_floor, "Noise", threshold=threshold)
                    draw_power_bar(threshold, "Threshold")
                    draw_power_bar(power_db, "Current", threshold=threshold)

                    if is_recording:
                        total_samples = sum(len(s) for s in current_samples)
                        print(make_row(f"🔴 Recording: {duration:.1f}s ({total_samples} samples)"))
                    draw_footer(f"Status: {'RECORDING' if is_recording else 'MONITORING'}")

                    if should_record and not is_recording:
                        # Start new recording - include pre-buffer for capturing transmission start
                        is_recording = True
                        current_samples = list(pre_buffer) + [samples]  # Include pre-buffer
                        pre_buffer = []
                        current_start_time = datetime.now()

                    elif should_record and is_recording:
                        # Continue recording - add samples to buffer
                        current_samples.append(samples)

                    elif not should_record and is_recording:
                        # Stop recording and save
                        is_recording = False
                        recording_count += 1

                        # Concatenate all captured samples
                        all_samples = np.concatenate(current_samples)
                        duration = len(all_samples) / self.sample_rate

                        timestamp = current_start_time.strftime("%Y%m%d_%H%M%S")
                        freq_mhz = self.center_freq / 1e6
                        output_file = os.path.join(output_dir,
                            f"transmission_{recording_count:04d}_{freq_mhz:.3f}MHz_{timestamp}.raw")

                        all_samples.tofile(output_file)
                        file_size = os.path.getsize(output_file)

                        # Save metadata
                        metadata_file = output_file.replace('.raw', '_metadata.txt')
                        with open(metadata_file, 'w') as f:
                            f.write(f"Center Frequency: {self.center_freq} Hz\n")
                            f.write(f"Sample Rate: {self.sample_rate} Hz\n")
                            f.write(f"LNA Gain: {self.lna_gain} dB\n")
                            f.write(f"VGA Gain: {self.vga_gain} dB\n")
                            f.write(f"Duration: {duration:.2f} seconds\n")
                            f.write(f"Samples: {len(all_samples)}\n")
                            f.write(f"Format: complex64 (interleaved float32 I/Q)\n")
                            f.write(f"Timestamp: {current_start_time.isoformat()}\n")
                            f.write(f"Squelch Threshold: {threshold:.1f} dB\n")
                            f.write(f"Noise Floor: {noise_floor:.1f} dB\n")

                        print(f"\n✅ Saved: {os.path.basename(output_file)} ({duration:.2f}s, {file_size/1024:.1f} KB)")

                        current_samples = []
                        current_start_time = None
                        last_signal_time = None

        except KeyboardInterrupt:
            # Handle Ctrl+C - show summary
            print("\033[2J\033[H", end="")
            print(f"╔{'═' * (inner_width + 2)}╗")
            print(make_row("IQ RECORDER WIZARD - SESSION COMPLETE"))
            print(f"╠{'═' * (inner_width + 2)}╣")
            print(make_row(""))
            print(make_row("📊 Session Summary:"))
            print(make_row(""))
            print(make_row(f"   Total recordings: {recording_count}"))
            print(make_row(f"   Output directory: {output_dir}/"))
            print(make_row(f"   Frequency: {self.center_freq / 1e6:.3f} MHz"))
            print(make_row(f"   Noise floor: {noise_floor:.1f} dB"))
            print(make_row(f"   Squelch threshold: {threshold:.1f} dB"))
            print(make_row(""))

            # Save any ongoing recording
            if is_recording and current_samples:
                recording_count += 1
                all_samples = np.concatenate(current_samples)
                duration = len(all_samples) / self.sample_rate

                timestamp = current_start_time.strftime("%Y%m%d_%H%M%S")
                freq_mhz = self.center_freq / 1e6
                output_file = os.path.join(output_dir,
                    f"transmission_{recording_count:04d}_{freq_mhz:.3f}MHz_{timestamp}.raw")

                all_samples.tofile(output_file)

                metadata_file = output_file.replace('.raw', '_metadata.txt')
                with open(metadata_file, 'w') as f:
                    f.write(f"Center Frequency: {self.center_freq} Hz\n")
                    f.write(f"Sample Rate: {self.sample_rate} Hz\n")
                    f.write(f"LNA Gain: {self.lna_gain} dB\n")
                    f.write(f"VGA Gain: {self.vga_gain} dB\n")
                    f.write(f"Duration: {duration:.2f} seconds\n")
                    f.write(f"Samples: {len(all_samples)}\n")
                    f.write(f"Format: complex64 (interleaved float32 I/Q)\n")
                    f.write(f"Timestamp: {current_start_time.isoformat()}\n")
                    f.write(f"Squelch Threshold: {threshold:.1f} dB\n")
                    f.write(f"Noise Floor: {noise_floor:.1f} dB\n")

                print(make_row(f"✅ Final recording saved: {os.path.basename(output_file)}"))
                print(make_row(""))

            print(f"╚{'═' * (inner_width + 2)}╝")

        finally:
            # Always cleanup the continuous capture
            continuous_capture.stop()

    def quick_record(self, threshold_db, output_dir="recordings", hangtime=0.5):
        """
        Quick recording mode with a known threshold - skips calibration.

        Args:
            threshold_db: Signal detection threshold in dB
            output_dir: Directory to save recordings
            hangtime: Seconds to keep recording after signal drops (default: 0.5)
        """
        os.makedirs(output_dir, exist_ok=True)

        # Get terminal width for consistent display
        term_width = min(shutil.get_terminal_size().columns, 80)
        inner_width = term_width - 4

        def make_row(content):
            return f"║ {content:<{inner_width}}║"

        def draw_power_bar(power_db, label="Power", threshold=None):
            bar_width = inner_width - 25
            min_db, max_db = -60, 0

            if power_db == -np.inf:
                filled = 0
            else:
                normalized = (power_db - min_db) / (max_db - min_db)
                filled = int(max(0, min(1, normalized)) * bar_width)

            bar = "█" * filled + "░" * (bar_width - filled)

            if power_db == -np.inf:
                power_str = "  -∞  "
            else:
                power_str = f"{power_db:6.1f}"

            if threshold is not None:
                thresh_pos = int(((threshold - min_db) / (max_db - min_db)) * bar_width)
                thresh_pos = max(0, min(bar_width - 1, thresh_pos))
                bar_list = list(bar)
                if 0 <= thresh_pos < len(bar_list):
                    bar_list[thresh_pos] = "│"
                bar = "".join(bar_list)

            print(make_row(f"{label}: {power_str} dB [{bar}]"))

        print(f"╔{'═' * (inner_width + 2)}╗")
        print(make_row(f"QUICK RECORD MODE - {self.center_freq / 1e6:.3f} MHz"))
        print(make_row(f"Threshold: {threshold_db:.1f} dB │ Hangtime: {hangtime}s"))
        print(make_row(f"Output: {output_dir}/"))
        print(f"╠{'═' * (inner_width + 2)}╣")
        print(make_row("Starting continuous capture..."))
        print(f"╚{'═' * (inner_width + 2)}╝")

        recording_count = 0
        is_recording = False
        current_samples = []
        current_start_time = None
        last_signal_time = None
        noise_floor = threshold_db  # Initialize with threshold, will be updated during monitoring

        # Pre-buffer settings
        pre_buffer_chunks = 2  # 200ms pre-buffer (2 x 100ms chunks)
        pre_buffer = []

        # Start continuous capture
        continuous_capture = ContinuousCapture(
            center_freq=self.center_freq,
            sample_rate=self.sample_rate,
            lna_gain=self.lna_gain,
            vga_gain=self.vga_gain
        )
        continuous_capture.start()

        try:
            while True:
                samples = continuous_capture.get_samples(timeout=0.5)

                if samples is not None:
                    power_db = self.calculate_power(samples)
                    current_time = time.time()
                    signal_present = power_db > threshold_db

                    if signal_present:
                        last_signal_time = current_time

                    should_record = signal_present or (
                        last_signal_time is not None and
                        (current_time - last_signal_time) < hangtime
                    )

                    # Manage pre-buffer
                    if not is_recording:
                        pre_buffer.append(samples)
                        if len(pre_buffer) > pre_buffer_chunks:
                            pre_buffer.pop(0)

                    # Update display
                    if is_recording:
                        duration = current_time - current_start_time.timestamp()
                        status = f"🔴 Recording: {duration:.1f}s"
                    else:
                        status = "⏳ Waiting for signal..."

                    # Clear and redraw
                    print("\033[2J\033[H", end="")
                    print(f"╔{'═' * (inner_width + 2)}╗")
                    print(make_row(f"QUICK RECORD - {self.center_freq / 1e6:.3f} MHz"))
                    print(make_row(f"LNA: {self.lna_gain} dB │ VGA: {self.vga_gain} dB"))
                    print(f"╠{'═' * (inner_width + 2)}╣")
                    print(make_row(status))
                    print(make_row(f"📊 Total recordings: {recording_count}"))
                    print(make_row(f"Threshold: {threshold_db:.1f} dB"))
                    print(make_row(f"Current Power: {power_db:.1f} dB"))
                    print(f"╠{'═' * (inner_width + 2)}╣")
                    print(make_row("Press Ctrl+C to stop"))
                    print(f"╚{'═' * (inner_width + 2)}╝")

                    if should_record and not is_recording:
                        # Start recording
                        is_recording = True
                        current_samples = list(pre_buffer) + [samples]
                        pre_buffer = []
                        current_start_time = datetime.now()

                    elif should_record and is_recording:
                        current_samples.append(samples)

                    elif not should_record and is_recording:
                        # Stop and save
                        is_recording = False
                        recording_count += 1

                        all_samples = np.concatenate(current_samples)
                        duration = len(all_samples) / self.sample_rate

                        timestamp = current_start_time.strftime("%Y%m%d_%H%M%S")
                        freq_mhz = self.center_freq / 1e6
                        output_file = os.path.join(output_dir,
                            f"transmission_{recording_count:04d}_{freq_mhz:.3f}MHz_{timestamp}.raw")

                        all_samples.tofile(output_file)
                        file_size = os.path.getsize(output_file)

                        # Save metadata
                        metadata_file = output_file.replace('.raw', '_metadata.txt')
                        with open(metadata_file, 'w') as f:
                            f.write(f"Center Frequency: {self.center_freq} Hz\n")
                            f.write(f"Sample Rate: {self.sample_rate} Hz\n")
                            f.write(f"LNA Gain: {self.lna_gain} dB\n")
                            f.write(f"VGA Gain: {self.vga_gain} dB\n")
                            f.write(f"Duration: {duration:.2f} seconds\n")
                            f.write(f"Samples: {len(all_samples)}\n")
                            f.write(f"Format: complex64 (interleaved float32 I/Q)\n")
                            f.write(f"Timestamp: {current_start_time.isoformat()}\n")
                            f.write(f"Squelch Threshold: {threshold_db:.1f} dB\n")
                            f.write(f"Noise Floor: {noise_floor:.1f} dB\n")

                        print(f"\n✅ Saved: {os.path.basename(output_file)} ({duration:.2f}s)")

                        current_samples = []
                        current_start_time = None
                        last_signal_time = None

        except KeyboardInterrupt:
            print("\n")
            print(f"╔{'═' * (inner_width + 2)}╗")
            print(make_row("RECORDING STOPPED"))
            print(f"╠{'═' * (inner_width + 2)}╣")
            print(make_row(f"Total recordings: {recording_count}"))
            print(make_row(f"Output directory: {output_dir}/"))

            # Save any ongoing recording
            if is_recording and current_samples:
                recording_count += 1
                all_samples = np.concatenate(current_samples)
                duration = len(all_samples) / self.sample_rate

                timestamp = current_start_time.strftime("%Y%m%d_%H%M%S")
                freq_mhz = self.center_freq / 1e6
                output_file = os.path.join(output_dir,
                    f"transmission_{recording_count:04d}_{freq_mhz:.3f}MHz_{timestamp}.raw")

                all_samples.tofile(output_file)

                metadata_file = output_file.replace('.raw', '_metadata.txt')
                with open(metadata_file, 'w') as f:
                    f.write(f"Center Frequency: {self.center_freq} Hz\n")
                    f.write(f"Sample Rate: {self.sample_rate} Hz\n")
                    f.write(f"LNA Gain: {self.lna_gain} dB\n")
                    f.write(f"VGA Gain: {self.vga_gain} dB\n")
                    f.write(f"Duration: {duration:.2f} seconds\n")
                    f.write(f"Samples: {len(all_samples)}\n")
                    f.write(f"Format: complex64 (interleaved float32 I/Q)\n")
                    f.write(f"Timestamp: {current_start_time.isoformat()}\n")
                    f.write(f"Squelch Threshold: {threshold_db:.1f} dB\n")
                    f.write(f"Noise Floor: {noise_floor:.1f} dB\n")

                print(make_row(f"✅ Final recording saved"))

            print(f"╚{'═' * (inner_width + 2)}╝")

        finally:
            continuous_capture.stop()

def main():
    parser = argparse.ArgumentParser(description="IQ Signal Recorder using HackRF One")
    parser.add_argument('-f', '--frequency', type=float, default=100.0,
                        help='Center frequency in MHz (default: 100)')
    parser.add_argument('-s', '--sample-rate', type=float, default=2.0,
                        help='Sample rate in MHz (default: 2)')
    parser.add_argument('-g', '--gain', type=float, default=40,
                        help='RF gain in dB (default: 40) - sets both LNA and VGA')
    parser.add_argument('--lna', type=int, default=None,
                        help='LNA gain 0-40 dB in 8dB steps (overrides -g)')
    parser.add_argument('--vga', type=int, default=None,
                        help='VGA gain 0-62 dB in 2dB steps (overrides -g)')
    parser.add_argument('-t', '--threshold', type=float, default=-30,
                        help='Signal detection threshold in dB (default: -30)')
    parser.add_argument('-d', '--duration', type=float, default=5,
                        help='Recording duration in seconds (default: 5)')
    parser.add_argument('-o', '--output', type=str, default=None,
                        help='Output filename (default: auto-generated)')
    parser.add_argument('--output-dir', type=str, default='recordings',
                        help='Output directory for recordings (default: recordings)')
    parser.add_argument('--hangtime', type=float, default=0.5,
                        help='Seconds to keep recording after signal drops (default: 0.5)')
    parser.add_argument('-m', '--monitor', action='store_true',
                        help='Continuous monitoring mode')
    parser.add_argument('-r', '--record', action='store_true',
                        help='Quick record mode with known threshold (use -t to set)')
    parser.add_argument('-l', '--list-devices', action='store_true',
                        help='List available SDR devices')
    parser.add_argument('-p', '--playback', type=str, default=None,
                        help='Playback/transmit IQ data from file')
    parser.add_argument('-v', '--visualize', action='store_true',
                        help='Visualize signal strength in terminal')
    parser.add_argument('-w', '--wizard', action='store_true',
                        help='Interactive wizard mode for calibration and recording')
    parser.add_argument('--debug', action='store_true',
                        help='Run diagnostic debug mode')

    args = parser.parse_args()

    recorder = IQRecorder(
        center_freq=args.frequency * 1e6,
        sample_rate=args.sample_rate * 1e6,
        gain=args.gain,
        lna_gain=args.lna,
        vga_gain=args.vga
    )

    if args.list_devices:
        recorder.list_devices()
        return

    try:
        recorder.connect()

        if args.debug:
            # Debug mode - run diagnostics
            recorder.run_debug()
        elif args.playback:
            # Playback mode - transmit recorded IQ data
            recorder.playback_iq(args.playback)
        elif args.visualize:
            # Visualization mode - show signal strength graph
            recorder.visualize_signal(duration=0)  # 0 = run indefinitely
        elif args.wizard:
            # Wizard mode - interactive calibration and recording
            recorder.wizard_mode(output_dir=args.output_dir)
        elif args.record:
            # Quick record mode - use known threshold
            recorder.quick_record(
                threshold_db=args.threshold,
                output_dir=args.output_dir,
                hangtime=args.hangtime
            )
        elif args.monitor:
            # Continuous monitoring mode
            recorder.continuous_monitor(
                threshold_db=args.threshold,
                record_duration=args.duration,
                output_dir=args.output_dir
            )
        else:
            # Single recording mode
            recorder.record_iq(
                duration=args.duration,
                output_file=args.output,
                threshold_db=args.threshold
            )

    except Exception as e:
        print(f"Error: {e}")
        raise
    finally:
        recorder.close()


if __name__ == "__main__":
    main()
