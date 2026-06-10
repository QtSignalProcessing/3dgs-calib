#!/bin/bash
# Download the KITTI-360 data used in the 3DGS-Calib paper.
#
# The paper uses three driving segments:
#   Sequence 0009  frames 980-1058    (straight driving)
#   Sequence 0009  frames 2854-2932   (sharp turn)
#   Sequence 0010  frames 3390-3468   (zigzag / lane change)
#
# KITTI-360 requires free registration at:
#   https://www.cvlibs.net/datasets/kitti-360/user_login.php
#
# After registering, download the files listed below from:
#   https://www.cvlibs.net/datasets/kitti-360/download.php
#
# This script sets up the expected directory layout and optionally
# runs wget if you provide your KITTI-360 download cookies/credentials.

set -e

KITTI360_ROOT="${1:-./data/kitti360}"
echo "Target directory: $KITTI360_ROOT"
mkdir -p "$KITTI360_ROOT"

# -----------------------------------------------------------------------
# Files needed (download manually from the KITTI-360 website)
# -----------------------------------------------------------------------
echo ""
echo "=== Required KITTI-360 downloads ==="
echo ""
echo "Please download the following files from:"
echo "  https://www.cvlibs.net/datasets/kitti-360/download.php"
echo ""
echo "1. Calibration (all sequences share one calibration folder):"
echo "   calibration.zip  (~2 MB)"
echo "   → extract to: $KITTI360_ROOT/calibration/"
echo ""
echo "2. Perspective images — sequence 0009 (contains frames 980-2932):"
echo "   data_2d_raw_0009.zip  (~15 GB)"
echo "   → extract to: $KITTI360_ROOT/data_2d_raw/2013_05_28_drive_0009_sync/"
echo "   (only image_00/ and image_01/ are required)"
echo ""
echo "3. Perspective images — sequence 0010 (contains frames 3390-3468):"
echo "   data_2d_raw_0010.zip  (~5 GB)"
echo "   → extract to: $KITTI360_ROOT/data_2d_raw/2013_05_28_drive_0010_sync/"
echo ""
echo "4. LiDAR scans — sequence 0009:"
echo "   data_3d_velodyne_0009.zip  (~3.5 GB)"
echo "   → extract to: $KITTI360_ROOT/data_3d_raw/2013_05_28_drive_0009_sync/"
echo ""
echo "5. LiDAR scans — sequence 0010:"
echo "   data_3d_velodyne_0010.zip  (~1.5 GB)"
echo "   → extract to: $KITTI360_ROOT/data_3d_raw/2013_05_28_drive_0010_sync/"
echo ""
echo "6. Vehicle poses — sequence 0009:"
echo "   data_poses_0009.zip  (~1 MB)"
echo "   → extract poses.txt to: $KITTI360_ROOT/2013_05_28_drive_0009_sync/poses.txt"
echo ""
echo "7. Vehicle poses — sequence 0010:"
echo "   data_poses_0010.zip  (~1 MB)"
echo "   → extract poses.txt to: $KITTI360_ROOT/2013_05_28_drive_0010_sync/poses.txt"
echo ""
echo "Total download: ~25 GB"
echo ""

# -----------------------------------------------------------------------
# Expected directory layout after extraction
# -----------------------------------------------------------------------
echo "=== Expected directory layout ==="
echo ""
echo "$KITTI360_ROOT/"
echo "├── calibration/"
echo "│   ├── perspective.txt            (cam00/01 intrinsics)"
echo "│   ├── calib_cam_to_velo.txt      (cam00 → velodyne)"
echo "│   ├── calib_cam_to_pose.txt      (all cams → pose sensor)"
echo "│   ├── image_02.yaml              (fisheye cam02 MEI params)"
echo "│   └── image_03.yaml              (fisheye cam03 MEI params)"
echo "├── 2013_05_28_drive_0009_sync/"
echo "│   └── poses.txt"
echo "├── 2013_05_28_drive_0010_sync/"
echo "│   └── poses.txt"
echo "├── data_2d_raw/"
echo "│   ├── 2013_05_28_drive_0009_sync/"
echo "│   │   └── image_00/data_rect/*.png"
echo "│   └── 2013_05_28_drive_0010_sync/"
echo "│       └── image_00/data_rect/*.png"
echo "└── data_3d_raw/"
echo "    ├── 2013_05_28_drive_0009_sync/"
echo "    │   └── velodyne_points/data/*.bin"
echo "    └── 2013_05_28_drive_0010_sync/"
echo "        └── velodyne_points/data/*.bin"
echo ""

# -----------------------------------------------------------------------
# Verify layout
# -----------------------------------------------------------------------
check_file() {
    if [ -f "$1" ]; then
        echo "  [OK]    $1"
    else
        echo "  [MISS]  $1"
    fi
}

check_dir() {
    if [ -d "$1" ]; then
        N=$(find "$1" -maxdepth 1 -name "$2" | wc -l)
        echo "  [OK]    $1  ($N files matching $2)"
    else
        echo "  [MISS]  $1"
    fi
}

echo "=== Verifying layout ==="
check_file "$KITTI360_ROOT/calibration/perspective.txt"
check_file "$KITTI360_ROOT/calibration/calib_cam_to_velo.txt"
check_file "$KITTI360_ROOT/calibration/calib_cam_to_pose.txt"
check_file "$KITTI360_ROOT/2013_05_28_drive_0009_sync/poses.txt"
check_file "$KITTI360_ROOT/2013_05_28_drive_0010_sync/poses.txt"
check_dir  "$KITTI360_ROOT/data_2d_raw/2013_05_28_drive_0009_sync/image_00/data_rect" "*.png"
check_dir  "$KITTI360_ROOT/data_2d_raw/2013_05_28_drive_0010_sync/image_00/data_rect" "*.png"
check_dir  "$KITTI360_ROOT/data_3d_raw/2013_05_28_drive_0009_sync/velodyne_points/data" "*.bin"
check_dir  "$KITTI360_ROOT/data_3d_raw/2013_05_28_drive_0010_sync/velodyne_points/data" "*.bin"
echo ""
echo "After verifying, set data_root in configs/ to: $KITTI360_ROOT"
echo "Or use the default path by symlinking:"
echo "  ln -s /path/to/your/kitti360 $KITTI360_ROOT"
