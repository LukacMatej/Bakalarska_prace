#!/usr/bin/env python3
"""
Detection + Classification Pipeline with libcamera source
First detects numbers on screen, then classifies the detected regions.
Sends detected number to PHP server when runner passes by.

Usage:
  python3 classificate.py --detect-hef detect_best.hef --classify-hef classificate_best.hef --server-url http://your-server.com/api.php
"""

import os
import sys
import argparse
import time
import traceback
import requests
from collections import defaultdict

import gi
gi.require_version('Gst', '1.0')
from gi.repository import Gst, GLib

import numpy as np
import cv2
from datetime import datetime

# Try to import Hailo libs
try:
    import hailo
except Exception as e:
    print(f"Warning: Could not import Hailo libraries: {e}")
    hailo = None


def LIBCAMERA_SOURCE_PIPELINE(width=1280, height=720, framerate=30):
    """Libcamera source pipeline"""
    return (f"libcamerasrc "
            f"! video/x-raw, width={width}, height={height}, framerate={framerate}/1, format=NV12 "
            f"! queue name=source_queue leaky=downstream max-size-buffers=2 max-size-bytes=0 max-size-time=0 "
            f"! videoconvert n-threads=3 name=source_convert qos=false "
            f"! video/x-raw, pixel-aspect-ratio=1/1, format=RGB, width={width}, height={height} ")


class DetectionClassificationPipeline:
    def __init__(self, detect_hef, classify_hef, width=1280, height=720, framerate=30, 
                 display=True, detect_threshold=0.5, classify_threshold=0.5, 
                 server_url=None, no_detection_timeout=2.0, save_screenshots=True, screenshot_dir='screenshots'):
        Gst.init(None)
        self.detect_hef = os.path.abspath(os.path.expanduser(detect_hef))
        self.classify_hef = os.path.abspath(os.path.expanduser(classify_hef))
        self.width = width
        self.height = height
        self.framerate = framerate
        self.display = display
        self.detect_threshold = detect_threshold
        self.classify_threshold = classify_threshold
        self.pipeline = None
        self.loop = None
        self.frame_count = 0
        self.detection_count = 0
        self.last_print_time = time.time()
        
        # Server sending configuration
        self.server_url = server_url
        self.no_detection_timeout = no_detection_timeout
        
        # Tracking state for sending to server
        self.current_number = None
        self.last_detection_time = None
        self.number_sent = False
        self.number_history = defaultdict(lambda: {'count': 0, 'total_conf': 0.0, 'last_seen': 0})
        
        # Screenshot configuration
        self.save_screenshots = save_screenshots
        self.screenshot_dir = screenshot_dir
        self.last_screenshot_time = 0
        self.screenshot_interval = 0.5  # Save screenshot at most every 0.5 seconds
        
        # Create screenshot directory if needed
        if self.save_screenshots:
            os.makedirs(self.screenshot_dir, exist_ok=True)
            print(f"Screenshots will be saved to: {os.path.abspath(self.screenshot_dir)}")

    def build_pipeline_string(self):
        """Build GStreamer pipeline with detection -> classification cascade"""
        source_str = LIBCAMERA_SOURCE_PIPELINE(self.width, self.height, self.framerate)

        # Detection branch
        primary = f"""
            queue name=det_input_q leaky=downstream max-size-buffers=2 max-size-bytes=0 max-size-time=0 !
            hailocropper name=det_crop
                so-path=/usr/lib/aarch64-linux-gnu/hailo/tappas/post_processes/cropping_algorithms/libwhole_buffer.so 
                function-name=create_crops
                use-letterbox=true
                resize-method=inter-area
                internal-offset=true
            hailoaggregator name=det_agg
            
            det_crop. ! queue name=det_bypass_q leaky=downstream max-size-buffers=10 max-size-bytes=0 max-size-time=0 ! det_agg.sink_0
            
            det_crop. !
                queue name=det_scale_q leaky=downstream max-size-buffers=2 max-size-bytes=0 max-size-time=0 !
                videoscale name=det_videoscale n-threads=2 qos=false !
                queue name=det_convert_q leaky=downstream max-size-buffers=2 max-size-bytes=0 max-size-time=0 !
                video/x-raw, pixel-aspect-ratio=1/1 !
                videoconvert name=det_videoconvert n-threads=2 !
                queue name=det_hailonet_q leaky=downstream max-size-buffers=2 max-size-bytes=0 max-size-time=0 !
                hailonet name=det_hailonet
                    hef-path={self.detect_hef}
                    batch-size=1
                    nms-score-threshold={self.detect_threshold}
                    nms-iou-threshold=0.45
                    vdevice-group-id=1
                    force-writable=true !
                queue name=det_hailofilter_q leaky=downstream max-size-buffers=2 max-size-bytes=0 max-size-time=0 !
                hailofilter name=det_hailofilter config-path=detection-labels.json
                    so-path=/usr/lib/aarch64-linux-gnu/hailo/tappas/post_processes/libyolo_hailortpp_post.so
                    qos=false !
                queue name=det_output_q leaky=downstream max-size-buffers=2 max-size-bytes=0 max-size-time=0 !
                det_agg.sink_1
            
            det_agg. ! queue name=det_wrapper_output_q leaky=downstream max-size-buffers=2 max-size-bytes=0 max-size-time=0 !
            tee name=det_tee !
        """

        # Dummy sink for detection tee
        primary_display = """
            queue name=det_display_q leaky=downstream max-size-buffers=2 max-size-bytes=0 max-size-time=0 !
            fakesink name=det_display sync=false
        """

        # Classification branch
        secondary = f"""
            det_tee. !
            queue name=cls_input_q leaky=downstream max-size-buffers=2 max-size-bytes=0 max-size-time=0 !
            hailocropper name=cls_crop
                so-path=/usr/lib/aarch64-linux-gnu/hailo/tappas/post_processes/cropping_algorithms/libdetection_croppers.so
                function-name=all_detections
                use-letterbox=true
                resize-method=inter-area
                internal-offset=true
            hailoaggregator name=cls_agg
            
            cls_crop. ! queue name=cls_bypass_q leaky=downstream max-size-buffers=10 max-size-bytes=0 max-size-time=0 ! cls_agg.sink_0
            
            cls_crop. !
                queue name=cls_scale_q leaky=downstream max-size-buffers=2 max-size-bytes=0 max-size-time=0 !
                videoscale name=cls_videoscale n-threads=2 qos=false !
                queue name=cls_convert_q leaky=downstream max-size-buffers=2 max-size-bytes=0 max-size-time=0 !
                video/x-raw, pixel-aspect-ratio=1/1 !
                videoconvert name=cls_videoconvert n-threads=2 !
                queue name=cls_hailonet_q leaky=downstream max-size-buffers=2 max-size-bytes=0 max-size-time=0 !
                hailonet name=cls_hailonet
                    hef-path={self.classify_hef}
                    batch-size=1
                    vdevice-group-id=1
                    force-writable=true !
                queue name=cls_hailofilter_q leaky=downstream max-size-buffers=2 max-size-bytes=0 max-size-time=0 !
                hailofilter name=cls_hailofilter config-path=classification-labels.json
                    so-path=/usr/lib/aarch64-linux-gnu/hailo/tappas/post_processes/libyolo_hailortpp_post.so
                    qos=false !
                queue name=cls_output_q leaky=downstream max-size-buffers=2 max-size-bytes=0 max-size-time=0 !
                cls_agg.sink_1
            
            cls_agg. ! queue name=cls_wrapper_output_q leaky=downstream max-size-buffers=2 max-size-bytes=0 max-size-time=0 !
            tee name=cls_tee !
        """

        # Dummy sink for classification tee
        secondary_display = """
            queue name=cls_display_q leaky=downstream max-size-buffers=2 max-size-bytes=0 max-size-time=0 !
            fakesink name=cls_display sync=false
        """

        # Final display branch
        final_branch = """
            cls_tee. !
            queue name=final_wrapper_q leaky=downstream max-size-buffers=2 max-size-bytes=0 max-size-time=0 !
            hailooverlay name=final_overlay ! queue name=final_display_q leaky=downstream max-size-buffers=2 ! videoconvert n-threads=3 !
        """

        # Final display sink
        if self.display:
            final_display = "fpsdisplaysink name=final_display video-sink=waylandsink sync=false text-overlay=true"
        else:
            final_display = "fakesink name=final_display sync=false"

        # Assemble full pipeline
        pipeline = f"{source_str} ! {primary} {primary_display} {secondary} {secondary_display} {final_branch} {final_display}"
        return pipeline

    def build(self):
        """Create GStreamer pipeline"""
        pipeline_str = self.build_pipeline_string()
        print("Creating detection + classification pipeline...\n")
        
        try:
            self.pipeline = Gst.parse_launch(pipeline_str)
        except GLib.Error as e:
            print(f"Failed to create pipeline: {e}")
            raise

        # Setup bus messages
        bus = self.pipeline.get_bus()
        bus.add_signal_watch()
        bus.connect("message", self.on_message)

    def on_message(self, bus, message):
        """Handle GStreamer bus messages"""
        t = message.type
        if t == Gst.MessageType.EOS:
            print("End-of-stream")
            if self.loop:
                self.loop.quit()
        elif t == Gst.MessageType.ERROR:
            err, dbg = message.parse_error()
            print(f"Gst Error: {err}\n{dbg}")
            if self.loop:
                self.loop.quit()
        elif t == Gst.MessageType.WARNING:
            warn, dbg = message.parse_warning()
            print(f"Gst Warning: {warn}")

    def send_number_to_server(self, number, confidence):
        """Send detected number to PHP server"""
        if not self.server_url:
            return
        
        try:
            timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
            data = {
                'number': number,
                'confidence': confidence,
                'timestamp': timestamp
            }
            
            print(f"\n{'='*60}")
            print(f"📤 SENDING TO SERVER: {number} (confidence: {confidence:.3f})")
            print(f"   URL: {self.server_url}")
            print(f"   Time: {timestamp}")
            print(f"{'='*60}\n")
            # response = requests.post("http://www.kolaja.info/kamerous/setWhatever.php?number="+number)
            response = requests.post(self.server_url, json=data, timeout=5)
            
            if response.status_code == 200:
                print(f"✅ Successfully sent to server!")
                print(f"   Response: {response.text[:100]}")
            else:
                print(f"⚠️ Server returned status code: {response.status_code}")
                
        except requests.exceptions.Timeout:
            print(f"❌ Timeout sending to server")
        except requests.exceptions.ConnectionError:
            print(f"❌ Connection error - server may be unreachable")
        except Exception as e:
            print(f"❌ Error sending to server: {e}")

    def save_screenshot(self, frame_data, number_str, confidence, bbox=None):
        """Save screenshot of detected number"""
        if not self.save_screenshots:
            return
        
        current_time = time.time()
        # Throttle screenshot saving
        if current_time - self.last_screenshot_time < self.screenshot_interval:
            return
        
        try:
            # Generate filename with timestamp and detected number
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]  # milliseconds
            filename = f"detection_{timestamp}_num{number_str}_conf{confidence:.2f}.jpg"
            filepath = os.path.join(self.screenshot_dir, filename)
            
            # Save the frame
            cv2.imwrite(filepath, frame_data)
            self.last_screenshot_time = current_time
            print(f"  📸 Screenshot saved: {filename}")
            
        except Exception as e:
            print(f"  ⚠️  Failed to save screenshot: {e}")
    
    def check_and_send_number(self):
        """Check if we should send the number to server (called periodically)"""
        current_time = time.time()
        
        # Check if we have a current number that hasn't been sent
        if self.current_number and not self.number_sent and self.last_detection_time:
            time_since_last_detection = current_time - self.last_detection_time
            
            # If no detection for the timeout period, send the number
            if time_since_last_detection >= self.no_detection_timeout:
                # Get the most confident reading for this number
                history = self.number_history[self.current_number]
                avg_confidence = history['total_conf'] / history['count'] if history['count'] > 0 else 0.0
                
                # Send to server
                self.send_number_to_server(self.current_number, avg_confidence)
                self.number_sent = True
                
                print(f"\n🏁 Runner passed! Number '{self.current_number}' recorded (seen {history['count']} times)")
                
                # Reset for next detection
                self.current_number = None
                self.number_history.clear()
        
        return True  # Keep the timer running

    def attach_classification_probe(self):
        """Attach pad probe to read classification results"""
        if not self.pipeline:
            print("Pipeline not built yet.")
            return
        
        elem = self.pipeline.get_by_name("cls_hailofilter")
        if not elem:
            print("cls_hailofilter element not found in pipeline")
            return
        
        srcpad = elem.get_static_pad("src")
        if not srcpad:
            print("Could not get src pad of cls_hailofilter")
            return

        print("Attaching probe to classification output...")

        def probe_callback(pad, info):
            """Process classification results"""
            buf = info.get_buffer()
            if buf is None:
                return Gst.PadProbeReturn.OK

            self.frame_count += 1

            try:
                if hailo is None:
                    return Gst.PadProbeReturn.OK

                roi = hailo.get_roi_from_buffer(buf)
                
                # Get frame dimensions
                width, height = None, None
                try:
                    caps = pad.get_current_caps()
                    if caps:
                        s = caps.get_structure(0)
                        width = s.get_value('width')
                        height = s.get_value('height')
                except Exception:
                    pass
                
                objects = roi.get_objects()
                
                # Print pipeline status every 30 frames
                if self.frame_count % 30 == 0:
                    print(f"[Frame {self.frame_count}] Pipeline running, classified objects: {len(objects)}")

                if not objects:
                    return Gst.PadProbeReturn.OK

                # Throttle output to avoid overwhelming terminal
                current_time = time.time()
                if current_time - self.last_print_time < 0.2:
                    return Gst.PadProbeReturn.OK
                self.last_print_time = current_time

                # Group digits by parent ROI (detection)
                grouped = {}
                for obj in objects:
                    try:
                        parent_id = None
                        if hasattr(obj, 'get_parent_id'):
                            parent_id = obj.get_parent_id()
                        elif hasattr(obj, 'parent_id'):
                            parent_id = obj.parent_id

                        label = str(obj.get_label()) if hasattr(obj, 'get_label') else str(getattr(obj, 'label', '?'))
                        conf = float(obj.get_confidence()) if hasattr(obj, 'get_confidence') else getattr(obj, 'confidence', 0)
                        
                        # Skip dummy/background labels
                        if label.lower() in ['dummy', 'background', 'unknown']:
                            continue
                        
                        # Get bbox for sorting
                        bbox = None
                        x_pos = 0
                        if hasattr(obj, 'get_bbox'):
                            b = obj.get_bbox()
                            if b and width and height:
                                x1 = int(b.xmin() * width)
                                y1 = int(b.ymin() * height)
                                x2 = int(b.xmax() * width)
                                y2 = int(b.ymax() * height)
                                bbox = [x1, y1, x2, y2]
                                x_pos = x1
                        
                        # Store digits with their x position (for sorting left→right)
                        grouped.setdefault(parent_id, []).append((x_pos, label, conf, bbox))
                    except Exception as e:
                        continue

                # Process and display results grouped by detection
                if grouped:
                    timestamp = time.strftime("%H:%M:%S")
                    
                    for parent_id, digits in grouped.items():
                        # Sort digits by x position (left to right)
                        digits.sort(key=lambda x: x[0])
                        
                        # Filter by confidence threshold
                        digits = [(x, l, c, b) for x, l, c, b in digits if c >= self.classify_threshold]
                        if not digits:
                            continue
                        
                        # Build number string
                        number_str = ''.join(d[1] for d in digits)
                        mean_conf = sum(d[2] for d in digits) / len(digits)
                        
                        # Get bounding box
                        bbox = None
                        if digits and digits[0][3]:
                            x1 = min(d[3][0] for d in digits if d[3])
                            y1 = min(d[3][1] for d in digits if d[3])
                            x2 = max(d[3][2] for d in digits if d[3])
                            y2 = max(d[3][3] for d in digits if d[3])
                            bbox = [x1, y1, x2, y2]
                        
                        print(f"[{timestamp}] Detected NUMBER: '{number_str}' (confidence: {mean_conf:.3f}) at {bbox}")
                        self.detection_count += 1
                        
                        # Extract frame data for screenshot
                        if self.save_screenshots:
                            try:
                                # Get frame data from buffer
                                caps = pad.get_current_caps()
                                if caps and buf:
                                    # Map buffer to read pixel data
                                    success, map_info = buf.map(Gst.MapFlags.READ)
                                    if success:
                                        # Convert buffer to numpy array
                                        frame_array = np.ndarray(
                                            shape=(height, width, 3),
                                            dtype=np.uint8,
                                            buffer=map_info.data
                                        )
                                        # Convert RGB to BGR for OpenCV
                                        frame_bgr = cv2.cvtColor(frame_array, cv2.COLOR_RGB2BGR)
                                        
                                        # Save screenshot with detection info
                                        self.save_screenshot(frame_bgr, number_str, mean_conf, bbox)
                                        
                                        buf.unmap(map_info)
                            except Exception as e:
                                print(f"  ⚠️  Error capturing frame: {e}")
                        
                        # Track this number for sending to server
                        if number_str != self.current_number:
                            # New number detected
                            if self.current_number and not self.number_sent:
                                # Previous number wasn't sent yet, might be still visible
                                print(f"  ⚠️  Number changed from '{self.current_number}' to '{number_str}'")
                            
                            self.current_number = number_str
                            self.number_sent = False
                            self.number_history.clear()
                        
                        # Update tracking
                        self.last_detection_time = time.time()
                        self.number_history[number_str]['count'] += 1
                        self.number_history[number_str]['total_conf'] += mean_conf
                        self.number_history[number_str]['last_seen'] = time.time()

            except Exception as e:
                print(f"Classification probe exception: {e}")
                traceback.print_exc()

            return Gst.PadProbeReturn.OK

        srcpad.add_probe(Gst.PadProbeType.BUFFER, probe_callback)
        print("Classification probe attached.\n")

    def run(self):
        """Run the pipeline"""
        self.build()
        self.attach_classification_probe()
        
        print("Starting pipeline...")
        state = self.pipeline.set_state(Gst.State.PLAYING)
        if state == Gst.StateChangeReturn.FAILURE:
            print("Failed to start pipeline.")
            return

        self.loop = GLib.MainLoop()
        
        # Set up periodic check for sending numbers (every 100ms)
        GLib.timeout_add(100, self.check_and_send_number)
        
        try:
            print("=" * 60)
            print("DETECTION + CLASSIFICATION PIPELINE RUNNING")
            print("=" * 60)
            print(f"Camera: {self.width}x{self.height} @ {self.framerate}fps")
            print(f"Detection threshold: {self.detect_threshold}")
            print(f"Classification threshold: {self.classify_threshold}")
            if self.server_url:
                print(f"Server URL: {self.server_url}")
                print(f"No-detection timeout: {self.no_detection_timeout}s")
            else:
                print("Server URL: Not configured (won't send data)")
            print()
            print("Point camera at numbers on screen...")
            print("Press Ctrl+C to stop.")
            print("=" * 60)
            print()
            self.loop.run()
        except KeyboardInterrupt:
            print("\n\nInterrupted by user.")
        finally:
            print()
            print(f"Total frames processed: {self.frame_count}")
            print(f"Total numbers detected: {self.detection_count}")
            print("\nStopping pipeline...")
            self.pipeline.set_state(Gst.State.NULL)
            print("Pipeline stopped.")


def main():
    parser = argparse.ArgumentParser(description="Number detection + classification using libcamera")
    parser.add_argument('--detect-hef', required=True, help='Detection HEF model file')
    parser.add_argument('--classify-hef', required=True, help='Classification HEF model file')
    parser.add_argument('--width', type=int, default=1280, help='Camera width (default: 1280)')
    parser.add_argument('--height', type=int, default=720, help='Camera height (default: 720)')
    parser.add_argument('--framerate', type=int, default=30, help='Camera framerate (default: 30)')
    parser.add_argument('--detect-threshold', type=float, default=0.5, help='Detection confidence threshold (default: 0.5)')
    parser.add_argument('--classify-threshold', type=float, default=0.5, help='Classification confidence threshold (default: 0.5)')
    parser.add_argument('--no-display', action='store_true', help='Disable video display')
    
    # Server configuration
    parser.add_argument('--server-url', help='Python server url to send detected numbers to (e.g., http://your-server.com/receive)')
    parser.add_argument('--timeout', type=float, default=2.0, help='Time without detection before sending number (seconds, default: 2.0)')
    
    # Screenshot configuration
    parser.add_argument('--save-screenshots', action='store_true', default=True, help='Save screenshots when detections occur (default: True)')
    parser.add_argument('--no-screenshots', action='store_true', help='Disable screenshot saving')
    parser.add_argument('--screenshot-dir', default='screenshots', help='Directory to save screenshots (default: screenshots)')
    
    args = parser.parse_args()

    # Check if HEF files exist
    if not os.path.isfile(args.detect_hef):
        print(f"Error: Detection HEF file not found: {args.detect_hef}")
        sys.exit(1)
    
    if not os.path.isfile(args.classify_hef):
        print(f"Error: Classification HEF file not found: {args.classify_hef}")
        sys.exit(1)

    # Check if label files exist
    if not os.path.isfile('detection-labels.json'):
        print("Warning: detection-labels.json not found")
    if not os.path.isfile('classification-labels.json'):
        print("Warning: classification-labels.json not found")

    print()
    print("=" * 60)
    print("DETECTION + CLASSIFICATION PIPELINE")
    print("=" * 60)
    print(f"Detection model: {args.detect_hef}")
    print(f"Classification model: {args.classify_hef}")
    print(f"Resolution: {args.width}x{args.height}")
    print(f"Framerate: {args.framerate}fps")
    print(f"Detection threshold: {args.detect_threshold}")
    print(f"Classification threshold: {args.classify_threshold}")
    print(f"Display: {'Enabled' if not args.no_display else 'Disabled'}")
    if args.server_url:
        print(f"Server URL: {args.server_url}")
        print(f"No-detection timeout: {args.timeout}s")
    save_screenshots = args.save_screenshots and not args.no_screenshots
    print(f"Screenshots: {'Enabled' if save_screenshots else 'Disabled'}")
    if save_screenshots:
        print(f"Screenshot directory: {args.screenshot_dir}")
    print("=" * 60)
    print()

    # Create and run pipeline
    pipeline = DetectionClassificationPipeline(
        detect_hef=args.detect_hef,
        classify_hef=args.classify_hef,
        width=args.width,
        height=args.height,
        framerate=args.framerate,
        display=(not args.no_display),
        detect_threshold=args.detect_threshold,
        classify_threshold=args.classify_threshold,
        server_url=args.server_url,
        no_detection_timeout=args.timeout,
        save_screenshots=save_screenshots,
        screenshot_dir=args.screenshot_dir
    )

    pipeline.run()


if __name__ == '__main__':
    main()
