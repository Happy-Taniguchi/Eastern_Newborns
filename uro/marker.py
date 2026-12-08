import sys
import cv2
from cv2 import aruco
import numpy as np


# ==========================================================
# Global variables
# ==========================================================

dictionary = None
camera_matrix = None
dist_coeffs = None

# OpenCV 5.x ArUco detector
aruco_detector = None


# ==========================================================
# Initialize ArUco markers
# ==========================================================

def init_markers(params):

    global dictionary
    global camera_matrix
    global dist_coeffs
    global aruco_detector

    # ------------------------------------------------------
    # ArUco dictionary
    # ------------------------------------------------------

    dictionary_type = aruco.DICT_4X4_50
    dictionary_name = '4X4_50'

    dictionary = aruco.getPredefinedDictionary(
        dictionary_type
    )

    # ------------------------------------------------------
    # Camera calibration check
    # ------------------------------------------------------

    if (
        'cameras' not in params
        or dictionary_name not in params['cameras']
    ):

        print('No camera calibration')
        sys.exit(0)

    camera_inf = params['cameras'][dictionary_name]

    # ------------------------------------------------------
    # Camera matrix
    # ------------------------------------------------------

    camera_matrix = np.asarray(
        camera_inf['camera-matrix'],
        dtype=np.float64
    )

    # ------------------------------------------------------
    # Distortion coefficients
    # ------------------------------------------------------

    dist_coeffs = np.asarray(
        camera_inf['dist-coeffs'],
        dtype=np.float64
    )

    # ------------------------------------------------------
    # Check camera matrix
    # ------------------------------------------------------

    if camera_matrix.shape != (3, 3):

        print(
            'ERROR: Invalid camera matrix shape:',
            camera_matrix.shape
        )

        sys.exit(0)

    # ------------------------------------------------------
    # OpenCV 5.x ArUco detector
    # ------------------------------------------------------

    detector_params = aruco.DetectorParameters()

    aruco_detector = aruco.ArucoDetector(
        dictionary,
        detector_params
    )

    print('ArUco marker detector initialized.')
    print(f'Dictionary: {dictionary_name}')
    print('Camera matrix:')
    print(camera_matrix)
    print('Distortion coefficients:')
    print(dist_coeffs)


# ==========================================================
# Estimate marker pose
# ==========================================================

def estimate_marker_pose(corner):

    """
    Estimate marker pose using solvePnP().

    OpenCV 5.xでは、古い
        aruco.estimatePoseSingleMarkers()
    に依存せず、solvePnP()を使用する。

    marker_length:
        15 mm
    """

    marker_length = 15.0

    half = marker_length / 2.0

    # ------------------------------------------------------
    # Marker 3D coordinates
    #
    # Marker center = origin
    #
    # Order:
    #   top-left
    #   top-right
    #   bottom-right
    #   bottom-left
    # ------------------------------------------------------

    object_points = np.array(
        [
            [-half,  half, 0.0],
            [ half,  half, 0.0],
            [ half, -half, 0.0],
            [-half, -half, 0.0]
        ],
        dtype=np.float64
    )

    # ------------------------------------------------------
    # Image coordinates
    # ------------------------------------------------------

    image_points = np.asarray(
        corner,
        dtype=np.float64
    ).reshape(4, 2)

    # ------------------------------------------------------
    # solvePnP
    # ------------------------------------------------------

    success, rvec, tvec = cv2.solvePnP(
        object_points,
        image_points,
        camera_matrix,
        dist_coeffs,
        flags=cv2.SOLVEPNP_IPPE_SQUARE
    )

    if not success:

        return None, None

    # ------------------------------------------------------
    # Remove unnecessary dimensions
    # ------------------------------------------------------

    rvec = np.asarray(
        rvec,
        dtype=np.float64
    ).reshape(3)

    tvec = np.asarray(
        tvec,
        dtype=np.float64
    ).reshape(3)

    return rvec, tvec


# ==========================================================
# Detect markers
# ==========================================================

def detect_markers(marker_ids, frame):

    global aruco_detector

    # ------------------------------------------------------
    # Create return array
    #
    # arm.py expects:
    #
    # vecs[idx] = [x, y, z, screen_x, screen_y]
    # ------------------------------------------------------

    vecs = [None] * len(marker_ids)

    # ------------------------------------------------------
    # Frame check
    # ------------------------------------------------------

    if frame is None:

        return frame, vecs

    # ------------------------------------------------------
    # Detector check
    # ------------------------------------------------------

    if aruco_detector is None:

        print(
            'ERROR: ArUco detector is not initialized.'
        )

        return frame, vecs

    # ------------------------------------------------------
    # Detect ArUco markers
    #
    # OpenCV 5.x
    # ------------------------------------------------------

    try:

        corners, ids, rejectedImgPoints = (
            aruco_detector.detectMarkers(frame)
        )

    except cv2.error as e:

        print(
            'ERROR: ArUco marker detection failed.'
        )

        print(e)

        return frame, vecs

    # ------------------------------------------------------
    # No markers detected
    # ------------------------------------------------------

    if (
        ids is None
        or corners is None
        or len(ids) == 0
    ):

        return frame, vecs

    # ------------------------------------------------------
    # Draw detected markers
    # ------------------------------------------------------

    try:

        aruco.drawDetectedMarkers(
            frame,
            corners,
            ids
        )

    except cv2.error:

        # Drawing failure should not stop robot operation.
        pass

    # ======================================================
    # Process each marker
    # ======================================================

    for corner, marker_id_array in zip(
        corners,
        ids
    ):

        # --------------------------------------------------
        # Convert marker ID to normal Python int
        #
        # ids[i] is normally:
        #     [4]
        #
        # so using it directly can cause NumPy array
        # comparison problems.
        # --------------------------------------------------

        try:

            marker_id = int(
                np.asarray(marker_id_array).reshape(-1)[0]
            )

        except (ValueError, TypeError, IndexError):

            continue

        # --------------------------------------------------
        # Convert corner coordinates
        # --------------------------------------------------

        try:

            marker_corners = np.asarray(
                corner,
                dtype=np.float64
            ).reshape(4, 2)

        except (ValueError, TypeError):

            continue

        # --------------------------------------------------
        # Marker center
        # --------------------------------------------------

        pxy = marker_corners.mean(
            axis=0
        )

        screen_x = int(
            round(float(pxy[0]))
        )

        screen_y = int(
            round(float(pxy[1]))
        )

        # --------------------------------------------------
        # Top-left corner
        # --------------------------------------------------

        left_top = marker_corners.min(
            axis=0
        )

        left_top_x = int(
            round(float(left_top[0]))
        )

        left_top_y = int(
            round(float(left_top[1]))
        )

        # ==================================================
        # Draw marker ID
        # ==================================================

        cv2.putText(
            frame,
            text=str(marker_id),
            org=(
                left_top_x,
                left_top_y
            ),
            fontFace=cv2.FONT_HERSHEY_SIMPLEX,
            fontScale=1.5,
            color=(0, 0, 255),
            thickness=4,
            lineType=cv2.LINE_AA
        )

        # ==================================================
        # Estimate marker pose
        # ==================================================

        rvec, tvec = estimate_marker_pose(
            marker_corners
        )

        if tvec is None:

            continue

        # --------------------------------------------------
        # Convert to 1-dimensional array
        # --------------------------------------------------

        tvec = np.asarray(
            tvec,
            dtype=np.float64
        ).reshape(3)

        # --------------------------------------------------
        # Original program reverses Y.
        #
        # Keep this behavior because arm.py expects the
        # original coordinate system.
        # --------------------------------------------------

        tvec[1] = -tvec[1]

        # ==================================================
        # Find marker ID in marker_ids
        # ==================================================

        try:

            # Convert every marker ID to Python int.
            marker_id_list = [
                int(x)
                for x in marker_ids
            ]

        except (TypeError, ValueError):

            continue

        if marker_id not in marker_id_list:

            continue

        idx = marker_id_list.index(
            marker_id
        )

        # ==================================================
        # Store result
        #
        # [camera X,
        #  camera Y,
        #  camera Z,
        #  screen X,
        #  screen Y]
        # ==================================================

        vecs[idx] = np.concatenate(
            [
                tvec,
                np.array(
                    [
                        float(screen_x),
                        float(screen_y)
                    ],
                    dtype=np.float64
                )
            ]
        )

    # ------------------------------------------------------
    # Return
    # ------------------------------------------------------

    return frame, vecs