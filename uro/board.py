"""
ChArUco Camera Calibration
OpenCV 5.0.0.93専用

Board:
    Dictionary     : DICT_4X4_50
    Squares X      : 5
    Squares Y      : 7
    Square length  : 0.0325 m
    Marker length  : 0.01625 m

Calibration:
    50 frames
    1 frame / second
    全24 ChArUco cornersが検出されたフレームのみ保存
"""

import time
import cv2
from cv2 import aruco

from util import write_params, read_params
from camera import initCamera, closeCamera, getCameraFrame


# ==========================================================
# Settings
# ==========================================================

DICTIONARY_NAME = "4X4_50"
DICTIONARY = aruco.DICT_4X4_50

SQUARES_X = 5
SQUARES_Y = 7

# [m]
SQUARE_LENGTH = 0.0325
MARKER_LENGTH = 0.01625

# Number of calibration frames
TOTAL_FRAME_COUNT = 50

# Minimum interval between captured frames [sec]
CAPTURE_INTERVAL = 1.0

# Display size
DISPLAY_SIZE = 720


# ==========================================================
# ChArUco detector
# ==========================================================

def create_charuco_detector():

    dictionary = aruco.getPredefinedDictionary(
        DICTIONARY
    )

    # OpenCV 5.x
    board = aruco.CharucoBoard(
        (SQUARES_X, SQUARES_Y),
        SQUARE_LENGTH,
        MARKER_LENGTH,
        dictionary
    )

    # ArUco detector parameters
    detector_params = aruco.DetectorParameters()

    # ChArUco parameters
    charuco_params = aruco.CharucoParameters()

    # OpenCV 5.x
    charuco_detector = aruco.CharucoDetector(
        board,
        charuco_params,
        detector_params
    )

    return board, charuco_detector


# ==========================================================
# Draw ChArUco corners
# ==========================================================

def draw_charuco_corners(
    frame,
    charuco_corners,
    charuco_ids
):
    """
    OpenCV 5.xのdrawDetectedCornersCharuco()を使用せず、
    cv2.circle()で直接描画する。

    これにより、
        _charucoCorners.total() == _charucoIds.total()
    のAssertionエラーを回避する。
    """

    if charuco_corners is None:
        return

    if charuco_ids is None:
        return

    corner_count = len(charuco_corners)
    id_count = len(charuco_ids)

    if corner_count != id_count:
        return

    for i in range(corner_count):

        try:

            x = int(charuco_corners[i][0][0])
            y = int(charuco_corners[i][0][1])

            corner_id = int(charuco_ids[i][0])

            # Corner
            cv2.circle(
                frame,
                (x, y),
                5,
                (255, 0, 0),
                -1
            )

            # ID
            cv2.putText(
                frame,
                str(corner_id),
                (x + 6, y - 6),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (0, 255, 255),
                1,
                cv2.LINE_AA
            )

        except (IndexError, TypeError, ValueError):

            # 異常なデータは描画しない
            continue


# ==========================================================
# Main
# ==========================================================

def main():

    print()
    print("========================================")
    print(" ChArUco Camera Calibration")
    print("========================================")
    print(f"OpenCV version : {cv2.__version__}")
    print(f"Dictionary    : {DICTIONARY_NAME}")
    print(
        f"Board         : "
        f"{SQUARES_X} x {SQUARES_Y}"
    )
    print(
        f"Square length : "
        f"{SQUARE_LENGTH} m"
    )
    print(
        f"Marker length : "
        f"{MARKER_LENGTH} m"
    )
    print(
        f"Frames        : "
        f"{TOTAL_FRAME_COUNT}"
    )
    print("========================================")
    print()

    # ------------------------------------------------------
    # OpenCV version check
    # ------------------------------------------------------

    if not cv2.__version__.startswith("5.0"):

        print(
            "WARNING:"
            f" OpenCV version is {cv2.__version__}"
        )

        print(
            "This program is designed for "
            "OpenCV 5.0.x."
        )

        print()

    # ------------------------------------------------------
    # Read parameters
    # ------------------------------------------------------

    params = read_params()

    # ------------------------------------------------------
    # Initialize camera
    # ------------------------------------------------------

    initCamera(params)

    # ------------------------------------------------------
    # Create ChArUco board and detector
    # ------------------------------------------------------

    board, charuco_detector = create_charuco_detector()

    # ------------------------------------------------------
    # Number of ChArUco inner corners
    # ------------------------------------------------------

    required_corners = (
        (SQUARES_X - 1)
        *
        (SQUARES_Y - 1)
    )

    print(
        f"Required ChArUco corners: "
        f"{required_corners}"
    )

    print()
    print(
        "Show the entire ChArUco board "
        "to the camera."
    )
    print(
        "Move the board to different "
        "positions and angles."
    )
    print()
    print(
        "When all corners are detected, "
        "one frame is captured automatically."
    )
    print()
    print("Press Q to quit.")
    print()

    # ------------------------------------------------------
    # Calibration data
    # ------------------------------------------------------

    all_corners = []
    all_ids = []

    image_size = None

    last_capture = time.time()

    calibration_finished = False

    try:

        # ==================================================
        # Camera loop
        # ==================================================

        while True:

            # ------------------------------------------------
            # Get camera frame
            # ------------------------------------------------

            frame = getCameraFrame()

            if frame is None:

                print(
                    "WARNING: "
                    "getCameraFrame() returned None."
                )

                time.sleep(0.01)

                continue

            # ------------------------------------------------
            # Validate frame
            # ------------------------------------------------

            if len(frame.shape) < 2:

                print(
                    "WARNING: "
                    "Invalid camera frame."
                )

                continue

            # ------------------------------------------------
            # Convert to grayscale
            # ------------------------------------------------

            gray = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2GRAY
            )

            # ------------------------------------------------
            # Image size
            #
            # OpenCV expects:
            #     (width, height)
            # ------------------------------------------------

            height, width = gray.shape[:2]

            image_size = (
                width,
                height
            )

            # ==================================================
            # ChArUco detection
            # ==================================================

            try:

                (
                    charuco_corners,
                    charuco_ids,
                    marker_corners,
                    marker_ids
                ) = charuco_detector.detectBoard(
                    gray
                )

            except cv2.error as e:

                print(
                    "WARNING: "
                    "ChArUco detection error:"
                )

                print(e)

                continue

            # ------------------------------------------------
            # Marker count
            # ------------------------------------------------

            marker_count = 0

            if marker_ids is not None:

                marker_count = len(marker_ids)

            # ------------------------------------------------
            # ChArUco corner count
            # ------------------------------------------------

            corner_count = 0
            id_count = 0

            if charuco_corners is not None:

                corner_count = len(
                    charuco_corners
                )

            if charuco_ids is not None:

                id_count = len(
                    charuco_ids
                )

            # ------------------------------------------------
            # Draw ArUco markers
            # ------------------------------------------------

            if (
                marker_corners is not None
                and marker_ids is not None
                and marker_count > 0
            ):

                try:

                    aruco.drawDetectedMarkers(
                        frame,
                        marker_corners,
                        marker_ids
                    )

                except cv2.error:

                    pass

            # ------------------------------------------------
            # Draw ChArUco corners
            # ------------------------------------------------

            if (
                charuco_corners is not None
                and charuco_ids is not None
                and corner_count == id_count
                and corner_count > 0
            ):

                draw_charuco_corners(
                    frame,
                    charuco_corners,
                    charuco_ids
                )

            # ==================================================
            # Status display
            # ==================================================

            if corner_count == id_count:

                status_text = (
                    f"ChArUco corners: "
                    f"{corner_count}/{required_corners}"
                )

            else:

                status_text = (
                    f"corner/id mismatch: "
                    f"{corner_count}/{id_count}"
                )

            cv2.putText(
                frame,
                status_text,
                (5, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 0, 255),
                2,
                cv2.LINE_AA
            )

            # ------------------------------------------------
            # Marker count
            # ------------------------------------------------

            cv2.putText(
                frame,
                f"ArUco markers: {marker_count}",
                (5, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                1,
                cv2.LINE_AA
            )

            # ==================================================
            # Capture calibration frame
            # ==================================================

            if (
                corner_count == required_corners
                and id_count == required_corners
                and time.time() - last_capture
                >= CAPTURE_INTERVAL
            ):

                # ------------------------------------------------
                # Make copies
                # ------------------------------------------------

                corners_copy = (
                    charuco_corners.copy()
                )

                ids_copy = (
                    charuco_ids.copy()
                )

                all_corners.append(
                    corners_copy
                )

                all_ids.append(
                    ids_copy
                )

                frame_count = len(
                    all_corners
                )

                print(
                    f"Captured frame "
                    f"{frame_count}/"
                    f"{TOTAL_FRAME_COUNT}"
                )

                last_capture = time.time()

                # ------------------------------------------------
                # Check required frame count
                # ------------------------------------------------

                if (
                    frame_count
                    >=
                    TOTAL_FRAME_COUNT
                ):

                    print()
                    print(
                        "========================================"
                    )

                    print(
                        "Calibration data collection completed."
                    )

                    print(
                        "Starting camera calibration..."
                    )

                    print(
                        "This may take several tens of seconds."
                    )

                    print(
                        "========================================"
                    )

                    calibration_finished = True

                    break

            # ==================================================
            # Resize display
            # ==================================================

            if frame.shape[0] == DISPLAY_SIZE:

                frame2 = frame

            else:

                frame2 = cv2.resize(
                    frame,
                    (
                        DISPLAY_SIZE,
                        DISPLAY_SIZE
                    )
                )

            # ------------------------------------------------
            # Show image
            # ------------------------------------------------

            cv2.imshow(
                "ChArUco Camera Calibration",
                frame2
            )

            # ------------------------------------------------
            # Keyboard
            # ------------------------------------------------

            key = (
                cv2.waitKey(1)
                &
                0xFF
            )

            if key == ord("q"):

                print()
                print(
                    "Calibration cancelled."
                )

                return

    finally:

        # ------------------------------------------------------
        # Camera cleanup
        # ------------------------------------------------------

        closeCamera()

        cv2.destroyAllWindows()

    # ==========================================================
    # Check calibration data
    # ==========================================================

    if not calibration_finished:

        return

    if len(all_corners) < 3:

        print(
            "ERROR: "
            "Not enough calibration frames."
        )

        return

    # ==========================================================
    # Convert ChArUco data to calibration points
    # ==========================================================

    all_object_points = []
    all_image_points = []

    print()
    print(
        "Preparing calibration points..."
    )

    for i, (corners, ids) in enumerate(
        zip(
            all_corners,
            all_ids
        )
    ):

        # ------------------------------------------------------
        # Validate corner / ID count
        # ------------------------------------------------------

        if (
            corners is None
            or ids is None
        ):

            print(
                f"Skipping frame {i + 1}: "
                "None data"
            )

            continue

        if len(corners) != len(ids):

            print(
                f"Skipping frame {i + 1}: "
                f"corner/id mismatch "
                f"{len(corners)}/"
                f"{len(ids)}"
            )

            continue

        # ------------------------------------------------------
        # Convert ChArUco corners to 3D/2D points
        #
        # OpenCV 5.x
        # ------------------------------------------------------

        try:

            obj_points, img_points = (
                board.matchImagePoints(
                    corners,
                    ids
                )
            )

        except cv2.error as e:

            print(
                f"Skipping frame {i + 1}: "
                "matchImagePoints error"
            )

            print(e)

            continue

        # ------------------------------------------------------
        # Validate result
        # ------------------------------------------------------

        if (
            obj_points is None
            or img_points is None
        ):

            print(
                f"Skipping frame {i + 1}: "
                "no matched points"
            )

            continue

        if len(obj_points) < 4:

            print(
                f"Skipping frame {i + 1}: "
                f"only {len(obj_points)} points"
            )

            continue

        # ------------------------------------------------------
        # Save
        # ------------------------------------------------------

        all_object_points.append(
            obj_points
        )

        all_image_points.append(
            img_points
        )

    # ==========================================================
    # Check valid calibration frames
    # ==========================================================

    valid_frame_count = len(
        all_object_points
    )

    print()
    print(
        f"Valid calibration frames: "
        f"{valid_frame_count}/"
        f"{TOTAL_FRAME_COUNT}"
    )

    if valid_frame_count < 3:

        print()
        print(
            "ERROR:"
        )

        print(
            "Not enough valid calibration frames."
        )

        return

    # ==========================================================
    # Camera calibration
    # ==========================================================

    print()
    print(
        "Calibrating camera..."
    )

    try:

        (
            reprojection_error,
            camera_matrix,
            dist_coeffs,
            rvecs,
            tvecs
        ) = cv2.calibrateCamera(
            all_object_points,
            all_image_points,
            image_size,
            None,
            None
        )

    except cv2.error as e:

        print()
        print(
            "ERROR: "
            "cv2.calibrateCamera() failed."
        )

        print(e)

        return

    # ==========================================================
    # Display result
    # ==========================================================

    print()
    print(
        "========================================"
    )

    print(
        "Camera calibration completed."
    )

    print(
        "========================================"
    )

    print()
    print(
        f"Re-projection error: "
        f"{reprojection_error:.6f}"
    )

    print()
    print(
        "Camera matrix:"
    )

    print(
        camera_matrix
    )

    print()
    print(
        "Distortion coefficients:"
    )

    print(
        dist_coeffs
    )

    # ==========================================================
    # Save parameters
    # ==========================================================

    params = read_params()

    if "cameras" not in params:

        params["cameras"] = {}

    params["cameras"][DICTIONARY_NAME] = {

        "camera-matrix":
            camera_matrix.tolist(),

        "dist-coeffs":
            dist_coeffs.tolist()
    }

    write_params(params)

    print()
    print(
        "========================================"
    )

    print(
        "Calibration parameters saved."
    )

    print(
        "========================================"
    )

    print()
    print(
        f"Dictionary: {DICTIONARY_NAME}"
    )

    print(
        "Saved keys:"
    )

    print(
        "  camera-matrix"
    )

    print(
        "  dist-coeffs"
    )

    print()


# ==========================================================
# Entry point
# ==========================================================

if __name__ == "__main__":

    main()