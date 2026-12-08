"""
infer.py

YOLO11 / Ultralytics 用
OpenVINOは使用しません。

目的:
    カメラ画像からYOLO11で物体を検出し、
    最も信頼度の高い物体の中心座標を返す。

入力:
    OpenCV BGR numpy.ndarray

推論:
    YOLO11
    imgsz=640

出力:
    cx, cy

既存 arm.py からは、

    from infer import Inference

    inference = Inference()

    cx, cy = inference.get(frame)

のように使用できます。
"""


import os
import sys
import time
import queue

import cv2
import numpy as np

from multiprocessing import (
    Process,
    Queue,
    freeze_support
)

from ultralytics import YOLO

from util import read_params
from camera import (
    initCamera,
    getCameraFrame,
    closeCamera
)


# ==========================================================
# 設定
# ==========================================================

# ----------------------------------------------------------
# YOLO11モデル
#
# 学習済みのbest.ptを指定してください。
# ----------------------------------------------------------

MODEL_PATH = os.path.join(
    "data",
    "model",
    "pumpkin.pt"
)


# ----------------------------------------------------------
# YOLO入力サイズ
# ----------------------------------------------------------

IMG_SIZE = 640


# ----------------------------------------------------------
# 信頼度閾値
#
# 0.25:
#   一般的な初期値
#
# 誤検出が多い場合:
#   0.40 ～ 0.60
# ----------------------------------------------------------

CONF_THRESHOLD = 0.25


# ----------------------------------------------------------
# NMS IoU
# ----------------------------------------------------------

IOU_THRESHOLD = 0.7


# ----------------------------------------------------------
# 推論デバイス
#
# "cpu"
# "0"
# "cuda:0"
#
# None:
#   Ultralytics側に任せる
# ----------------------------------------------------------

DEVICE = None


# ----------------------------------------------------------
# 最大キュー数
#
# 推論中に古いフレームが大量に溜まらないようにする。
# ----------------------------------------------------------

QUEUE_SIZE = 1


# ==========================================================
# 共通関数
# ==========================================================

def valid_number(value):
    """
    数値が有効か確認する。
    """

    try:

        return np.isfinite(value)

    except Exception:

        return False


# ==========================================================
# YOLO推論
# ==========================================================

def infer_img(
    img_que: Queue,
    result_que: Queue
):
    """
    別プロセスでYOLO11推論を実行する。
    """

    print()
    print(
        "=========================================="
    )

    print(
        " YOLO11 Inference Process"
    )

    print(
        "=========================================="
    )

    print(
        "Model:",
        MODEL_PATH
    )

    print(
        "Image size:",
        IMG_SIZE
    )

    print(
        "Confidence:",
        CONF_THRESHOLD
    )

    print(
        "IoU:",
        IOU_THRESHOLD
    )

    # ------------------------------------------------------
    # モデル確認
    # ------------------------------------------------------

    if not os.path.isfile(
        MODEL_PATH
    ):

        print()
        print(
            "ERROR: YOLO model not found."
        )

        print(
            MODEL_PATH
        )

        # 親プロセスへ終了通知
        try:

            result_que.put(
                (
                    np.nan,
                    np.nan
                )
            )

        except Exception:

            pass

        return

    # ------------------------------------------------------
    # YOLOモデル読み込み
    # ------------------------------------------------------

    print()
    print(
        "Loading YOLO11 model..."
    )

    try:

        model = YOLO(
            MODEL_PATH
        )

    except Exception as e:

        print()
        print(
            "ERROR: Failed to load YOLO model."
        )

        print(
            e
        )

        try:

            result_que.put(
                (
                    np.nan,
                    np.nan
                )
            )

        except Exception:

            pass

        return

    print(
        "YOLO model loaded."
    )

    # ------------------------------------------------------
    # モデル情報
    # ------------------------------------------------------

    try:

        print(
            "Task:",
            model.task
        )

    except Exception:

        pass

    try:

        print(
            "Names:",
            model.names
        )

    except Exception:

        pass

    # ------------------------------------------------------
    # デバイス表示
    # ------------------------------------------------------

    if DEVICE is None:

        print(
            "Device: Ultralytics default"
        )

    else:

        print(
            "Device:",
            DEVICE
        )

    print()
    print(
        "Inference process is ready."
    )

    # ======================================================
    # 推論ループ
    # ======================================================

    while True:

        # --------------------------------------------------
        # フレーム取得
        # --------------------------------------------------

        frame = img_que.get()

        # --------------------------------------------------
        # 終了
        # --------------------------------------------------

        if frame is None:

            print(
                "Stopping YOLO inference..."
            )

            break

        # --------------------------------------------------
        # フレーム確認
        # --------------------------------------------------

        if not isinstance(
            frame,
            np.ndarray
        ):

            print(
                "WARNING: "
                "Received invalid frame."
            )

            continue

        if frame.ndim != 3:

            print(
                "WARNING: "
                f"Invalid frame shape: {frame.shape}"
            )

            continue

        if frame.shape[2] != 3:

            print(
                "WARNING: "
                "Frame must have 3 channels."
            )

            continue

        # --------------------------------------------------
        # 推論開始
        # --------------------------------------------------

        start_time = time.time()

        try:

            # ------------------------------------------------
            # YOLO11 inference
            #
            # OpenCVのBGR ndarrayをそのまま渡せる。
            #
            # imgsz=640
            #   YOLO入力サイズ
            #
            # conf
            #   信頼度閾値
            #
            # iou
            #   NMS IoU
            #
            # verbose=False
            #   YOLOの大量ログを抑制
            #
            # rect=False
            #   640x640固定入力
            # ------------------------------------------------

            if DEVICE is None:

                results = model.predict(
                    source=frame,
                    imgsz=IMG_SIZE,
                    conf=CONF_THRESHOLD,
                    iou=IOU_THRESHOLD,
                    rect=False,
                    verbose=False
                )

            else:

                results = model.predict(
                    source=frame,
                    imgsz=IMG_SIZE,
                    conf=CONF_THRESHOLD,
                    iou=IOU_THRESHOLD,
                    rect=False,
                    device=DEVICE,
                    verbose=False
                )

        except Exception as e:

            print()
            print(
                "=========================================="
            )

            print(
                " YOLO INFERENCE ERROR"
            )

            print(
                "=========================================="
            )

            print(
                e
            )

            print(
                "=========================================="
            )

            # エラー時は検出なし
            try:

                result_que.put_nowait(
                    (
                        np.nan,
                        np.nan
                    )
                )

            except queue.Full:

                pass

            continue

        elapsed = (
            time.time()
            -
            start_time
        )

        print(
            f"YOLO inference: "
            f"{elapsed:.3f} sec"
        )

        # --------------------------------------------------
        # 結果確認
        # --------------------------------------------------

        if results is None:

            try:

                result_que.put_nowait(
                    (
                        np.nan,
                        np.nan
                    )
                )

            except queue.Full:

                pass

            continue

        if len(results) == 0:

            try:

                result_que.put_nowait(
                    (
                        np.nan,
                        np.nan
                    )
                )

            except queue.Full:

                pass

            continue

        # --------------------------------------------------
        # 1枚目の結果
        # --------------------------------------------------

        result = results[0]

        # --------------------------------------------------
        # Boxes取得
        # --------------------------------------------------

        boxes = result.boxes

        if boxes is None:

            print(
                "No boxes."
            )

            try:

                result_que.put_nowait(
                    (
                        np.nan,
                        np.nan
                    )
                )

            except queue.Full:

                pass

            continue

        # --------------------------------------------------
        # 検出数
        # --------------------------------------------------

        try:

            num_boxes = len(
                boxes
            )

        except Exception:

            num_boxes = 0

        if num_boxes == 0:

            print(
                "No detection."
            )

            try:

                result_que.put_nowait(
                    (
                        np.nan,
                        np.nan
                    )
                )

            except queue.Full:

                pass

            continue

        print(
            "Detected:",
            num_boxes
        )

        # ==================================================
        # 最も信頼度の高い検出を取得
        # ==================================================

        try:

            # ------------------------------------------------
            # xyxy
            #
            # [x1, y1, x2, y2]
            # ------------------------------------------------

            xyxy = (
                boxes.xyxy
                .detach()
                .cpu()
                .numpy()
            )

            # ------------------------------------------------
            # confidence
            # ------------------------------------------------

            confs = (
                boxes.conf
                .detach()
                .cpu()
                .numpy()
            )

            # ------------------------------------------------
            # class
            # ------------------------------------------------

            classes = (
                boxes.cls
                .detach()
                .cpu()
                .numpy()
            )

        except Exception as e:

            print(
                "ERROR: "
                "Failed to read YOLO boxes."
            )

            print(
                e
            )

            try:

                result_que.put_nowait(
                    (
                        np.nan,
                        np.nan
                    )
                )

            except queue.Full:

                pass

            continue

        # --------------------------------------------------
        # 最大confidence
        # --------------------------------------------------

        if len(confs) == 0:

            try:

                result_que.put_nowait(
                    (
                        np.nan,
                        np.nan
                    )
                )

            except queue.Full:

                pass

            continue

        max_index = int(
            np.argmax(confs)
        )

        confidence = float(
            confs[max_index]
        )

        # --------------------------------------------------
        # Bounding box
        # --------------------------------------------------

        x1, y1, x2, y2 = (
            xyxy[max_index]
        )

        # --------------------------------------------------
        # Center
        # --------------------------------------------------

        center_x = (
            float(x1)
            +
            float(x2)
        ) / 2.0

        center_y = (
            float(y1)
            +
            float(y2)
        ) / 2.0

        # --------------------------------------------------
        # Class
        # --------------------------------------------------

        class_id = int(
            classes[max_index]
        )

        try:

            class_name = (
                result.names[class_id]
            )

        except Exception:

            class_name = str(
                class_id
            )

        # --------------------------------------------------
        # Debug
        # --------------------------------------------------

        print(
            "  Detection:"
        )

        print(
            f"    class: "
            f"{class_id} ({class_name})"
        )

        print(
            f"    confidence: "
            f"{confidence:.4f}"
        )

        print(
            f"    box: "
            f"({x1:.1f}, "
            f"{y1:.1f}) - "
            f"({x2:.1f}, "
            f"{y2:.1f})"
        )

        print(
            f"    center: "
            f"({center_x:.1f}, "
            f"{center_y:.1f})"
        )

        # --------------------------------------------------
        # 結果送信
        # --------------------------------------------------

        try:

            result_que.put_nowait(
                (
                    center_x,
                    center_y
                )
            )

        except queue.Full:

            # 古い結果が残っている場合は
            # 推論を止めない。
            pass


# ==========================================================
# Inference class
# ==========================================================

class Inference:

    def __init__(self):

        # --------------------------------------------------
        # Image queue
        # --------------------------------------------------

        self.img_que = Queue(
            maxsize=QUEUE_SIZE
        )

        # --------------------------------------------------
        # Result queue
        # --------------------------------------------------

        self.result_que = Queue(
            maxsize=QUEUE_SIZE
        )

        # --------------------------------------------------
        # 最後に取得した座標
        # --------------------------------------------------

        self.cx = np.nan
        self.cy = np.nan

        # --------------------------------------------------
        # YOLO process
        # --------------------------------------------------

        self.pw = Process(
            target=infer_img,
            args=(
                self.img_que,
                self.result_que
            )
        )

        self.pw.start()

    # ======================================================
    # get
    # ======================================================

    def get(
        self,
        frame
    ):
        """
        カメラフレームをYOLOに渡して、
        検出物の中心座標を返す。

        Returns:
            cx, cy

        検出なしの場合:
            前回の座標を維持
        """

        # --------------------------------------------------
        # Frame check
        # --------------------------------------------------

        if frame is None:

            return (
                self.cx,
                self.cy
            )

        if not isinstance(
            frame,
            np.ndarray
        ):

            return (
                self.cx,
                self.cy
            )

        # --------------------------------------------------
        # Queueに空きがある場合のみ送信
        #
        # 推論中にフレームを大量に溜めない。
        # --------------------------------------------------

        if self.img_que.empty():

            try:

                # ------------------------------------------------
                # copyする
                #
                # カメラ側で同じnumpy配列が更新される
                # 場合への対策。
                # ------------------------------------------------

                frame_for_inference = (
                    frame.copy()
                )

                self.img_que.put_nowait(
                    frame_for_inference
                )

            except queue.Full:

                pass

        # --------------------------------------------------
        # 結果を取得
        #
        # 複数結果が溜まっている場合は最新を使う。
        # --------------------------------------------------

        latest_result = None

        while True:

            try:

                latest_result = (
                    self.result_que.get_nowait()
                )

            except queue.Empty:

                break

        # --------------------------------------------------
        # 結果更新
        # --------------------------------------------------

        if latest_result is not None:

            cx, cy = latest_result

            if (
                valid_number(cx)
                and valid_number(cy)
            ):

                self.cx = float(
                    cx
                )

                self.cy = float(
                    cy
                )

        return (
            self.cx,
            self.cy
        )

    # ======================================================
    # close
    # ======================================================

    def close(self):

        print(
            "Closing YOLO inference..."
        )

        # --------------------------------------------------
        # 終了命令
        # --------------------------------------------------

        try:

            self.img_que.put(
                None,
                timeout=2
            )

        except Exception:

            pass

        # --------------------------------------------------
        # 正常終了を待つ
        # --------------------------------------------------

        self.pw.join(
            timeout=5
        )

        # --------------------------------------------------
        # まだ動いている場合
        # --------------------------------------------------

        if self.pw.is_alive():

            print(
                "WARNING: "
                "YOLO process did not stop."
            )

            self.pw.terminate()

            self.pw.join()

        print(
            "YOLO inference closed."
        )


# ==========================================================
# Main
# ==========================================================

if __name__ == "__main__":

    # ------------------------------------------------------
    # Windows multiprocessing
    # ------------------------------------------------------

    freeze_support()

    # ------------------------------------------------------
    # Parameters
    # ------------------------------------------------------

    params = read_params()

    # ------------------------------------------------------
    # Camera
    # ------------------------------------------------------

    initCamera(
        params
    )

    # ------------------------------------------------------
    # Window
    # ------------------------------------------------------

    cv2.namedWindow(
        "window"
    )

    # ------------------------------------------------------
    # YOLO
    # ------------------------------------------------------

    inference = Inference()

    cx = np.nan
    cy = np.nan

    try:

        while True:

            # ------------------------------------------------
            # Camera frame
            # ------------------------------------------------

            frame = getCameraFrame()

            if frame is None:

                print(
                    "ERROR: "
                    "Camera frame is None"
                )

                continue

            # ------------------------------------------------
            # YOLO inference
            # ------------------------------------------------

            cx, cy = (
                inference.get(
                    frame
                )
            )

            # ------------------------------------------------
            # Draw detection
            # ------------------------------------------------

            if (
                valid_number(cx)
                and valid_number(cy)
            ):

                cv2.circle(
                    frame,
                    (
                        int(cx),
                        int(cy)
                    ),
                    10,
                    (255, 0, 0),
                    -1
                )

                cv2.putText(
                    frame,
                    "YOLO11",
                    (
                        int(cx) + 15,
                        int(cy)
                    ),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 0, 0),
                    2,
                    cv2.LINE_AA
                )

            # ------------------------------------------------
            # Display
            # ------------------------------------------------

            h, w = (
                frame.shape[:2]
            )

            if (
                h > 720
                or w > 720
            ):

                frame2 = cv2.resize(
                    frame,
                    (
                        720,
                        720
                    ),
                    interpolation=cv2.INTER_LINEAR
                )

            else:

                frame2 = frame

            cv2.imshow(
                "window",
                frame2
            )

            # ------------------------------------------------
            # Key
            # ------------------------------------------------

            key = (
                cv2.waitKey(1)
                &
                0xFF
            )

            if key == ord("q"):

                break

    except KeyboardInterrupt:

        print(
            "KeyboardInterrupt"
        )

    finally:

        # --------------------------------------------------
        # YOLO
        # --------------------------------------------------

        try:

            inference.close()

        except Exception as e:

            print(
                "WARNING: "
                f"Failed to close inference: {e}"
            )

        # --------------------------------------------------
        # Camera
        # --------------------------------------------------

        try:

            closeCamera()

        except Exception as e:

            print(
                "WARNING: "
                f"Failed to close camera: {e}"
            )

        # --------------------------------------------------
        # OpenCV
        # --------------------------------------------------

        cv2.destroyAllWindows()

        print(
            "Program finished."
        )
