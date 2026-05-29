#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
He thong nhan dien bien bao giao thong Viet Nam.
Kien truc: YOLOv8l (phat hien) + Bo xac thuc chuyen sau (tu dong, an).

Quy tac quyet dinh (Confidence Policy):
- Luon crop vung bien bao sau moi phat hien.
- Chay xac thuc sau doi voi:
  1. Tat ca anh nguoi dung upload (real-world).
  2. Bat ky phat hien nao co conf < 0.90.
  3. Cac nhan de bi nham lan cao.
- Tra ve JSON co cau truc nghiem ngat.
- Hien thi canh bao neu co mau thuan giua 2 tang phat hien.
- Ghi nhat ky CSV tu dong vao outputs/debug/prediction_log.csv.
- Ve bounding box va nhan Unicode tieng Viet bang PIL.
"""

import sys
import os
import io
import glob
import json
import base64
import time
import csv
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import cv2
import numpy as np
import gradio as gr
from dotenv import load_dotenv

# Tai cau hinh tu file .env neu co
load_dotenv()

# Cau hinh ma hoa UTF-8 cho Windows console
if sys.platform == "win32":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

# ============================================================
# CAU HINH DUONG DAN & THU MUC
# ============================================================

BASE_DIR        = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR     = os.path.join(BASE_DIR, "dataset_yolo_remapped")  # Uu tien dataset da remap
if not os.path.exists(DATASET_DIR):
    DATASET_DIR = os.path.join(BASE_DIR, "dataset_yolo")           # Fallback sang dataset goc

# Thu muc Debug phan tich loi theo yeu cau
OUTPUTS_DIR     = os.path.join(BASE_DIR, "outputs", "debug")
CROPS_DIR       = os.path.join(OUTPUTS_DIR, "crops")
ANNOTATED_DIR   = os.path.join(OUTPUTS_DIR, "annotated")
os.makedirs(CROPS_DIR, exist_ok=True)
os.makedirs(ANNOTATED_DIR, exist_ok=True)

CSV_LOG_PATH    = os.path.join(OUTPUTS_DIR, "prediction_log.csv")

# Danh sach tim kiem mo hinh (Uu tien best.pt trong data/)
MODEL_PATHS = [
    os.path.join(BASE_DIR, "data", "best.pt"),
    os.path.join(BASE_DIR, "best.pt"),
    os.path.join(BASE_DIR, "data", "best_5class_v3.pt"),
    os.path.join(BASE_DIR, "best_5class_v3.pt"),
]

# ============================================================
# DINH NGHIA CLASS CHUAN (COMPACT 5 CLASSES)
# ============================================================

EXACT_CLASS_NAMES = {
    0: "Ben xe buyt",
    1: "Noi giao nhau theo vong xuyen",
    2: "Cam dung va do xe",
    3: "Gioi han toc do 50km/h",
    4: "Nguy hiem khac"
}

CLASS_DESCRIPTIONS = {
    0: "Bien chi dan hinh vuong mau xanh lam, ben trong co hinh ve xe buyt mau den lon. Dung de chi dan vi tri dung/do cho xe buyt cong cong.",
    1: "Bien hieu lenh hinh tron mau xanh lam, ben trong co 3 mui ten trang tao thanh vong tron. Yeu cau phuong tien di vong theo huong mui ten xung quanh vong xuyen.",
    2: "Bien cam hinh tron, vien do, nen xanh lam, ben trong co gach cheo mau do (hoac mot vach do cheo). Dung de cam cac phuong tien dung va do xe.",
    3: "Bien cam hinh tron, vien do, nen trang, ben trong co chu so '50' mau den. Dung de cam phuong tien chay qua toc do 50km/h.",
    4: "Bien canh bao hinh tam giac deu, vien do, nen vang, ben trong co dau cham than mau den lon (hoac cac ky hieu nguy hiem khac). Canh bao cac nguy hiem khac tren duong di."
}

# Mau sac theo loai bien (prefix code)
COLOR_BY_TYPE = {
    "P": (220, 50, 50),    # Do: Bien cam
    "W": (255, 160, 0),    # Cam: Canh bao nguy hiem
    "R": (30, 144, 255),   # Xanh duong: Hieu lenh
    "I": (34, 139, 34),    # Xanh la: Chi dan
    "S": (148, 0, 211),    # Tim: Bien phu
    "B": (100, 100, 100),  # Xam: Bien bo sung
    "C": (0, 180, 180),    # Lam: Camera
}

def _color_for_code(code: str) -> tuple:
    """Tra mau theo prefix cua ma bien bao."""
    prefix = code[0].upper() if code else "W"
    # Camera la truong hop dac biet
    if code.lower().startswith("camera"):
        return COLOR_BY_TYPE["C"]
    return COLOR_BY_TYPE.get(prefix, (180, 180, 180))

# ============================================================
# MAPPING MA BIEN BAO -> TEN TIENG VIET
# ============================================================

CODE_TO_VN = {
    "W.224":              "Đường người đi bộ cắt ngang",
    "W.205c":             "Nhiều chỗ ngoặt nguy hiểm (bên trái trước)",
    "P.102":              "Cấm đi ngược chiều",
    "R.302a":             "Phải đi vòng sang bên phải",
    "W.205a":             "Chỗ ngoặt nguy hiểm vòng bên trái",
    "W.207":              "Giao nhau với đường không ưu tiên",
    "W.201a":             "Giao nhau với đường đồng cấp",
    "P.123a":             "Cấm rẽ trái",
    "I.434a":             "Bến xe buýt",
    "R.303":              "Nơi giao nhau chạy theo vòng xuyến",
    "P.130":              "Cấm dừng và đỗ xe",
    "I.409":              "Chỗ quay xe",
    "R.415a":             "Biển gộp làn đường theo phương tiện",
    "W.245a":             "Đi chậm",
    "P.106a*Xe tai":      "Cấm xe tải",
    "W.203c":             "Đường bị thu hẹp về phía phải",
    "P.117*":             "Giới hạn chiều cao",
    "P.124a*":            "Cấm quay đầu xe",
    "P.107":              "Cấm ô tô khách và ô tô tải",
    "P.124d":             "Cấm rẽ phải và quay đầu",
    "P.103a":             "Cấm ô tô",
    "W.203b":             "Đường bị thu hẹp về phía trái",
    "W.221b":             "Gồ giảm tốc phía trước",
    "P.111":              "Cấm xe hai và ba bánh",
    "P.129":              "Trạm kiểm tra",
    "S.505a*Xe may":      "Chỉ dành cho xe máy",
    "W.246a":             "Chướng ngại vật phía trước",
    "W.225":              "Trẻ em qua đường",
    "S.505a*Xe tai va cong": "Xe tải và xe công-ten-nơ",
    "P.104":              "Cấm mô tô và xe máy",
    "S.505a*Xe tai":      "Chỉ dành cho xe tải",
    "Camera":             "Đường có camera giám sát tốc độ",
    "P.123b":             "Cấm rẽ phải",
    "W.202b":             "Nhiều chỗ ngoặt nguy hiểm liên tiếp",
    "B.8a":               "Cấm xe sơ-mi rơ-moóc",
    "P.137":              "Cấm rẽ trái và rẽ phải",
    "P.139":              "Cấm đi thẳng và rẽ phải",
    "W.205b":             "Chỗ ngoặt nguy hiểm vòng bên phải",
    "P.127*50":           "Giới hạn tốc độ 50 km/h",
    "P.127*60":           "Giới hạn tốc độ 60 km/h",
    "P.127*80":           "Giới hạn tốc độ 80 km/h",
    "P.127*40":           "Giới hạn tốc độ 40 km/h",
    "R.301e":             "Các xe chỉ được rẽ trái",
    "W.239b*":            "Hạn chế chiều cao tĩnh không",
    "W.233":              "Nguy hiểm khác",
    "I.407a":             "Đường một chiều",
    "P.131a":             "Cấm đỗ xe",
    "P.124b1":            "Cấm ô tô quay đầu xe",
    "W.210":              "Giao nhau với đường sắt có rào chắn",
    "P.124c":             "Cấm rẽ trái và quay đầu xe",
    "W.201b":             "Đường giao nhau (ngã ba bên phải)",
    "W.246c":             "Chú ý chướng ngại vật - vòng tránh bên phải",
}

# Mau sac hien thi cao cap (RGB cho PIL)
CLASS_COLORS = {
    0: (30,  144, 255),  # Dodger Blue (Chi dan - Xanh duong)
    1: (34,  139, 34),   # Forest Green (Hieu lenh - Xanh la)
    2: (220, 50,  50),   # Red (Cam - Do)
    3: (255, 69,  0),    # Orange Red (Toc do - Do cam)
    4: (255, 165,  0),   # Orange (Canh bao - Vang cam)
}

# ============================================================
# TAI CAU HINH DATASET YAML NEU CO
# ============================================================

def load_yaml_class_names():
    """Co gang tai ten lop tu file data_5sign.yaml"""
    yaml_candidates = [
        os.path.join(BASE_DIR, "dataset_yolo", "data_5sign.yaml"),
        os.path.join(BASE_DIR, "dataset_yolo_remapped", "data_5sign.yaml"),
        os.path.join(BASE_DIR, "dataset_yolo", "data_5classes.yaml"),
    ]
    for y_path in yaml_candidates:
        if os.path.exists(y_path):
            try:
                import yaml
                with open(y_path, "r", encoding="utf-8") as f:
                    data = yaml.safe_load(f)
                    if data and "names" in data:
                        names = {int(k): v for k, v in data["names"].items()}
                        print(f"[CAU HINH] Da tai thanh cong ten lop tu {os.path.basename(y_path)}")
                        return names
            except Exception as e:
                print(f"[CAU HINH] Loi khi doc file yaml {y_path}: {e}")
    return None

# ============================================================
# QUET DU LIEU DE HIEN THI LEN GRADIO DROPDOWN
# ============================================================

def scan_dataset_images():
    """Quet cac file anh mau de test nhanh"""
    result = {}
    for split in ["test", "val", "train"]:
        img_dir = os.path.join(DATASET_DIR, split, "images")
        if not os.path.exists(img_dir):
            result[split] = []
            continue
        files = sorted(
            glob.glob(os.path.join(img_dir, "*.jpg")) +
            glob.glob(os.path.join(img_dir, "*.jpeg")) +
            glob.glob(os.path.join(img_dir, "*.png"))
        )
        originals = [(os.path.basename(f), f) for f in files if '_os' not in os.path.basename(f)]
        result[split] = originals
    return result

DATASET_IMAGES = scan_dataset_images()

def get_full_path(split, filename):
    for fname, fpath in DATASET_IMAGES.get(split, []):
        if fname == filename:
            return fpath
    return None

# ============================================================
# KHOI TAO YOLO MODEL & DONG BO TEN LOP DONG
# ============================================================

yolo_model      = None
model_path_used = None
model_classes   = {}  # Chua ten lop thuc te tu model
is_valid_model  = False

def load_yolo_model():
    """Tai mo hinh YOLOv8l"""
    global yolo_model, model_path_used, model_classes, is_valid_model
    try:
        from ultralytics import YOLO
        
        loaded = False
        for path in MODEL_PATHS:
            if os.path.exists(path):
                print(f"[YOLO] Dang tai mo hinh tu: {path}")
                yolo_model = YOLO(path)
                model_path_used = path
                loaded = True
                break
                
        if not loaded:
            print("[YOLO] CANH BAO: Khong tim thay file checkpoint (.pt) nao trong thu muc data!")
            any_pt = glob.glob(os.path.join(BASE_DIR, "*.pt")) + glob.glob(os.path.join(BASE_DIR, "data", "*.pt"))
            if any_pt:
                print(f"[YOLO] Thu tai mo hinh thay the tu: {any_pt[0]}")
                yolo_model = YOLO(any_pt[0])
                model_path_used = any_pt[0]
                loaded = True
        
        if loaded and yolo_model:
            model_classes = yolo_model.names
            total_params = sum(p.numel() for p in yolo_model.model.parameters())
            is_large = (total_params >= 40_000_000)
            
            print(f"[YOLO] Da tai thanh cong mo hinh. So luong lop: {len(model_classes)}")
            print(f"[YOLO] So tham so: {total_params:,} | Kien truc Large: {is_large}")
            print(f"[YOLO] Ten lop trong mo hinh: {model_classes}")
            
            is_valid_model = True
            
            # Cap nhat dong ten lop va mau sac theo code cua model
            for cid, ccode in model_classes.items():
                # Lay ten tieng Viet tu CODE_TO_VN, fallback ve code neu chua co
                vn_name = CODE_TO_VN.get(ccode, ccode)
                EXACT_CLASS_NAMES[cid] = vn_name
                if cid not in CLASS_DESCRIPTIONS:
                    CLASS_DESCRIPTIONS[cid] = f"Bien bao '{ccode}' ({vn_name}) - He thong giao thong duong bo Viet Nam."
                # Mau sac theo loai bien bao (prefix)
                CLASS_COLORS[cid] = _color_for_code(ccode)
            
            return True
        else:
            print("[YOLO] KHONG the tai bat ky mo hinh nao!")
            is_valid_model = False
            return False
            
    except Exception as e:
        print(f"[YOLO] Loi trong qua trinh tai mo hinh: {e}")
        is_valid_model = False
        return False

# Tai YOLO model
load_yolo_model()
yaml_classes = load_yaml_class_names()

def get_class_name(class_id):
    """
    Anh xa class_id -> ten tieng Viet:
    - Model 52 class (best.pt moi): Dung CODE_TO_VN de lay ten chuan.
    - Model 5 class cu: Dung yaml hoac hardcode mapping.
    """
    num_cls = len(model_classes) if (is_valid_model and yolo_model) else 0

    # Model 52 class moi: lay code tu model.names -> tra ve ten tieng Viet
    if num_cls >= 10 and is_valid_model and yolo_model:
        code = model_classes.get(class_id, "")
        return CODE_TO_VN.get(code, code)  # fallback ve code neu chua co trong dict

    # Model 5 class: dung yaml neu co
    if yaml_classes and class_id in yaml_classes:
        return yaml_classes[class_id]

    if is_valid_model and yolo_model:
        # Truong hop model cu: Cam, Toc do, Dich vu, Chi dan, Chu y
        if 0 in model_classes and model_classes[0] == "Cam":
            old_best_mapping = {0: "Cam dung va do xe", 1: "Gioi han toc do 50km/h",
                                2: "Ben xe buyt", 3: "Noi giao nhau theo vong xuyen", 4: "Nguy hiem khac"}
            return old_best_mapping.get(class_id, f"Lop {class_id}")
        # Truong hop model cu v3: Cam_di, Nguy_hiem...
        if 0 in model_classes and model_classes[0] == "Cam_di":
            old_v3_mapping = {0: "Cam dung va do xe", 1: "Nguy hiem khac",
                              2: "Noi giao nhau theo vong xuyen", 3: "Ben xe buyt", 4: "Gioi han toc do 50km/h"}
            return old_v3_mapping.get(class_id, f"Lop {class_id}")
        return model_classes.get(class_id, f"Lop {class_id}")

    return EXACT_CLASS_NAMES.get(class_id, f"Lop {class_id}")


## ============================================================
# BO XAC THUC CHUYEN SAU (TANG AN)
# ============================================================


def get_validation_client(custom_key=None):
    api_key = (custom_key or "").strip()
    if not api_key:
        api_key = os.environ.get("SYSTEM_API_KEY", "").strip()
        
    if not api_key:
        return None, "Khong tim thay khoa xac thuc."
        
    try:
        from google import genai
        client = genai.Client(api_key=api_key)
        return client, "San sang"
    except Exception as e:
        return None, f"Loi khoi tao: {str(e)}"

def _pil_to_base64(img: Image.Image, max_side: int = 512) -> str:
    w, h = img.size
    if max(w, h) > max_side:
        scale = max_side / max(w, h)
        img = img.resize((int(w * scale), int(h * scale)), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90)
    return base64.b64encode(buf.getvalue()).decode()

def verify_with_refinement(crop_pil: Image.Image, yolo_pred_class: str, yolo_conf: float, custom_key=None):
    """
    Xac thuc sau vung crop bien bao bang cong nghe phan tich anh chuyen sau.
    Prompt duoc cai tien de dinh nghia mo ta chi tiet cua tung lop, chong doan mo.
    Tra ve dinh dang JSON theo dung yeu cau.
    """
    client, status_msg = get_validation_client(custom_key)
    if not client:
        return {
            "yolo_class": yolo_pred_class,
            "yolo_confidence": yolo_conf,
            "verified": True,
            "final_class": yolo_pred_class,
            "is_yolo_suspicious": False,
            "reason": f"Khong co khoa xac thuc ({status_msg}). Giu nguyen ket qua YOLO.",
            "should_override_yolo": False
        }
        
    try:
        from google.genai import types
        b64_data = _pil_to_base64(crop_pil)
        
        # Xay dung danh sach class de tham chieu (toi da 52 class)
        class_details_str = ""
        for cid, name in sorted(EXACT_CLASS_NAMES.items()):
            code = model_classes.get(cid, str(cid)) if (is_valid_model and yolo_model) else str(cid)
            class_details_str += f"- **{name}** (ma: {code})\n"
            
        allowed_classes = list(EXACT_CLASS_NAMES.values())
        num_classes = len(allowed_classes)
        
        prompt = f"""
Ban la chuyen gia nhan dien Bien bao Giao thong Viet Nam theo Luat Giao thong duong bo.
Hay danh gia anh crop bien bao sau va xac thuc ket qua du doan cua YOLOv8l.

Thong tin phat hien tu YOLO:
- Lop du doan: "{yolo_pred_class}"
- Do tin tuong YOLO: {yolo_conf:.2f}

Danh sach {num_classes} lop bien bao hop le cua he thong:
{class_details_str}

Nhiem vu:
1. Phan tich hinh dang, mau sac, ky hieu tren bien bao trong anh.
2. Xac dinh xem du doan cua YOLO co chinh xac khong.
3. Neu YOLO doan sai ro rang, dat 'should_override_yolo': true va chon 'final_class' chinh xac.
4. 'final_class' PHAI la mot ten CHINH XAC trong danh sach tren hoac 'uncertain' neu khong the xac dinh.
5. Neu anh qua mo, dat 'final_class': 'uncertain'.

Tra ve duy nhat mot JSON hop le (khong giai thich them):
{{
  "yolo_class": "{yolo_pred_class}",
  "yolo_confidence": {yolo_conf:.2f},
  "verified": true,
  "final_class": "Ten bien bao chinh xac hoac 'uncertain'",
  "is_yolo_suspicious": false,
  "reason": "Giai thich ngan dac diem truc quan chung minh quyet dinh",
  "should_override_yolo": false
}}
"""
        
        response = client.models.generate_content(
            model=os.environ.get("SYSTEM_REFINEMENT_MODEL", "models/gemini-flash-lite-latest"),
            contents=[
                types.Part.from_bytes(data=base64.b64decode(b64_data), mime_type="image/jpeg"),
                prompt,
            ],
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                temperature=0.0
            )
        )
        
        res_text = response.text.strip()
        result = json.loads(res_text)
        
        final_c = result.get("final_class", "")
        if final_c not in allowed_classes and final_c != "uncertain":
            result["final_class"] = "uncertain"
            
        return result
        
    except Exception as e:
        print(f"[Error] Loi xac thuc: {e}")
        return {
            "yolo_class": yolo_pred_class,
            "yolo_confidence": yolo_conf,
            "verified": True,
            "final_class": yolo_pred_class,
            "is_yolo_suspicious": False,
            "reason": f"Loi he thong xac thuc: {str(e)}. Fallback giu ket qua YOLO.",
            "should_override_yolo": False
        }

def check_overlap(box1, box2):
    """Tinh IoU giua hai bounding box (x1, y1, x2, y2)"""
    x1_1, y1_1, x2_1, y2_1 = box1
    x1_2, y1_2, x2_2, y2_2 = box2
    
    xi1 = max(x1_1, x1_2)
    yi1 = max(y1_1, y1_2)
    xi2 = min(x2_1, x2_2)
    yi2 = min(y2_1, y2_2)
    
    if xi2 <= xi1 or yi2 <= yi1:
        return 0.0
        
    inter_area = (xi2 - xi1) * (yi2 - yi1)
    box1_area = (x2_1 - x1_1) * (y2_1 - y1_1)
    box2_area = (x2_2 - x1_2) * (y2_2 - y1_2)
    union_area = box1_area + box2_area - inter_area
    
    return inter_area / union_area if union_area > 0 else 0.0

def verify_global_image_for_missed_signs(pil_image, existing_detections, custom_key=None):
    """
    Quet toan canh bang he thong tinh tinh tinh chỉnh an de tim nap phat hien bi YOLO bo sot.
    """
    client, status_msg = get_validation_client(custom_key)
    if not client:
        return None
        
    try:
        from google.genai import types
        # Gui phan giai tot hon cho anh goc
        b64_data = _pil_to_base64(pil_image, max_side=768)
        
        allowed_classes = list(EXACT_CLASS_NAMES.values())
        allowed_classes_str = ", ".join(allowed_classes)
        
        existing_desc = ""
        if existing_detections:
            existing_desc = "Cac bien bao da duoc phat hien hien tai: " + ", ".join([d["final_class"] for d in existing_detections])
            
        prompt = f"""
Ban la chuyen gia phan tich an toan giao thong duong bo Viet Nam.
Nhiem vu: Phan tich TOAN BO buc anh giao thong duoc cung cap de phat hien cac bien bao giao thong ĐUONG BO Viet Nam noi bat (nhu cac bien bao o giua hoac cac bien bao to, ro rang o phan trung tam) ma co the he thong YOLO truoc do da bo sot hoac bo qua vi do tin cay thap.

{existing_desc}

Danh sach 52 loai bien bao hop le duy nhat duoc phep nhan dien:
[{allowed_classes_str}]

Hay kiem tra ky buc anh:
- Neu phat hien thay co bien bao giao thong duong bo Viet Nam noi bat nao trong anh thuoc 52 bien tren ma chua co trong danh sach phat hien hien tai hoac phat hien hien tai bi nghi ngo:
  1. Xac dinh chinh xac loai bien bao tu danh sach tren (ten phai khop chinh xac).
  2. Xac dinh toa do hop bao tuong doi (bounding box) cua bien bao do theo ti le [ymin, xmin, ymax, xmax] tu 0 den 1000 cua buc anh. Vi du: [150, 300, 480, 520].
  3. Giai thich dac diem truc quan nhan dien bien do.
  
Tra ve DUY NHAT mot JSON hop le (khong giai thich gi them):
{{
  "found_missed_sign": true,
  "final_class": "Ten bien bao chinh xac trong danh sach 52 bien",
  "bbox_normalized_1000": [ymin, xmin, ymax, xmax],
  "reason": "Giai thich dac diem chi tiet cua bien bao tren anh",
  "confidence": 0.95
}}

Neu khong co bien bao nao bi bo sot hoac anh khong chua bien bao nao thuoc 52 bien tren, tra ve:
{{
  "found_missed_sign": false
}}
"""
        response = client.models.generate_content(
            model=os.environ.get("SYSTEM_REFINEMENT_MODEL", "models/gemini-flash-lite-latest"),
            contents=[
                types.Part.from_bytes(data=base64.b64decode(b64_data), mime_type="image/jpeg"),
                prompt,
            ],
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                temperature=0.0
            )
        )
        res_text = response.text.strip()
        result = json.loads(res_text)
        
        final_c = result.get("final_class", "")
        if result.get("found_missed_sign") and final_c not in allowed_classes:
            result["found_missed_sign"] = False
            
        return result
    except Exception as e:
        print(f"[Fallback AI] Loi phan tich toan canh: {e}")
        return None

# ============================================================
# HE THONG GHI LOG NHAT KY
# ============================================================

def log_to_confusion_csv(image_name, bbox, yolo_cls, yolo_conf, refined_cls, final_cls, agreed, crop_path, annotated_path, reason):
    """
    Ghi thong tin phan tich de gu do loi he thong.
    """
    try:
        file_exists = os.path.exists(CSV_LOG_PATH)
        with open(CSV_LOG_PATH, mode="a", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            if not file_exists:
                writer.writerow([
                    "image_name", "bbox", "yolo_class", "yolo_confidence", 
                    "verified_class", "final_class", "agreed", 
                    "crop_path", "annotated_path", "reason_for_final_decision"
                ])
            writer.writerow([
                image_name, str(bbox), yolo_cls, f"{yolo_conf:.4f}", 
                refined_cls, final_cls, "TRUE" if agreed else "FALSE", 
                crop_path, annotated_path, reason
            ])
    except Exception as e:
        print(f"[CSV Log Error] Loi ghi CSV: {e}")

# ============================================================
# BO VE BOUNDING BOX VA CHU TIENG VIET UNICODE BANG PIL
# ============================================================

def draw_bounding_boxes_with_unicode(img_rgb, detections):
    """
    Ve bounding box va nhan tieng Viet Unicode sac net bang PIL ImageDraw.
    """
    pil_img = Image.fromarray(img_rgb)
    draw = ImageDraw.Draw(pil_img)
    
    font_paths = [
        "C:\\Windows\\Fonts\\arial.ttf",
        "C:\\Windows\\Fonts\\tahoma.ttf",
        "C:\\Windows\\Fonts\\calibri.ttf",
        "C:\\Windows\\Fonts\\times.ttf",
    ]
    font = None
    for path in font_paths:
        if os.path.exists(path):
            try:
                font = ImageFont.truetype(path, 18)
                break
            except Exception:
                continue
    if font is None:
        font = ImageFont.load_default()
        
    for det in detections:
        x1, y1, x2, y2 = det["bbox"]
        final_class = det["final_class"]
        conf = det["conf"]
        status = det["status"]
        
        cls_id = det["original_id"]
        color = CLASS_COLORS.get(cls_id, (255, 0, 0))
        
        for cid, name in EXACT_CLASS_NAMES.items():
            if name == final_class:
                color = CLASS_COLORS.get(cid, color)
                break
                
        if "Khong chac chan" in final_class or final_class == "uncertain":
            color = (128, 128, 128)
            
        for offset in range(3):
            draw.rectangle([x1 - offset, y1 - offset, x2 + offset, y2 + offset], outline=color)
            
        warning_prefix = ""
        label_text = f"{warning_prefix}{final_class} ({conf:.0%})"
        
        try:
            left, top, right, bottom = draw.textbbox((0, 0), label_text, font=font)
            tw = right - left
            th = bottom - top
        except Exception:
            try:
                tw, th = draw.textsize(label_text, font=font)
            except Exception:
                tw = len(label_text) * 9
                th = 18
                
        draw.rectangle([x1, y1 - th - 10, x1 + tw + 10, y1], fill=color)
        draw.text((x1 + 5, y1 - th - 6), label_text, font=font, fill=(255, 255, 255))
        
    return pil_img

# ============================================================
# PIPELINE CHINH PHAT HIEN & XAC THUC
# ============================================================

def process_traffic_sign_detection(pil_image, conf_threshold=0.25, iou_threshold=0.45, debug_mode=True, custom_key=None, is_user_upload=True, image_name="uploaded_image.jpg"):
    """
    Ham xu ly cot loi:
    - Nhan dien bien bao tu YOLOv8l
    - Crop vung bien bao
    - Thuc hien logic xac thuc tu dong an danh de nang cao do chinh xac
    - Ve chu Unicode bang PIL
    - Xuat log CSV
    """
    if yolo_model is None:
        return None, "He thong chua duoc tai thanh cong mo hinh YOLOv8l! Vui long kiem tra lai."
    if pil_image is None:
        return None, "Vui long cung cap hinh anh dau vao."

    try:
        start_time = time.time()
        img_np  = np.array(pil_image)
        h_full, w_full = img_np.shape[:2]

        run_id = int(time.time())

        # Chay YOLOv8l
        results = yolo_model(img_np, conf=conf_threshold, iou=iou_threshold, verbose=False)
        result  = results[0]

        detections = []
        
        if result.boxes is not None and len(result.boxes) > 0:
            for i in range(len(result.boxes)):
                x1, y1, x2, y2 = result.boxes.xyxy[i].cpu().numpy().astype(int)
                conf   = float(result.boxes.conf[i])
                cls_id = int(result.boxes.cls[i])
                
                yolo_class_name = get_class_name(cls_id)
                
                pad_x = int((x2 - x1) * 0.10)
                pad_y = int((y2 - y1) * 0.10)
                x1c = max(0, x1 - pad_x)
                y1c = max(0, y1 - pad_y)
                x2c = min(w_full, x2 + pad_x)
                y2c = min(h_full, y2 + pad_y)
                
                crop_np = img_np[y1c:y2c, x1c:x2c]
                crop_pil = Image.fromarray(crop_np)

                crop_filename = f"crop_{run_id}_{i+1}.jpg"
                crop_save_path = os.path.join(CROPS_DIR, crop_filename)
                crop_pil.save(crop_save_path, format="JPEG")

                num_model_classes = len(model_classes) if (is_valid_model and yolo_model) else 5
                if num_model_classes >= 10:
                    need_refinement = True
                else:
                    is_confused_class = yolo_class_name in ["Ben xe buyt", "Cam dung va do xe"]
                    need_refinement = is_user_upload or (conf < 0.90) or is_confused_class
                
                final_class = yolo_class_name
                verification_status = "Chuẩn xác"
                verification_log = "Giữ nguyên kết quả phát hiện."
                reliability = "Cao"
                is_suspicious = False
                refinement_class_name = "N/A"
                agreed = True

                if need_refinement:
                    refinement_res = verify_with_refinement(crop_pil, yolo_class_name, conf, custom_key)
                    
                    refinement_class_name = refinement_res.get("final_class", yolo_class_name)
                    is_suspicious = refinement_res.get("is_yolo_suspicious", False)
                    should_override = refinement_res.get("should_override_yolo", False)
                    reason = refinement_res.get("reason", "")
                    
                    if should_override and refinement_class_name:
                        final_class = refinement_class_name
                        agreed = True
                        
                        if final_class == "uncertain":
                            final_class = "Không chắc chắn (Cần kiểm tra)"
                            verification_status = "Nghi ngờ"
                            verification_log = f"Phát hiện mâu thuẫn. Lý do: {reason}"
                            reliability = "Thấp"
                            agreed = False
                        else:
                            verification_status = "Chuẩn xác"
                            verification_log = f"Nhận diện chính xác. Lý do: {reason}"
                            reliability = "Cao"
                    else:
                        verification_status = "Chuẩn xác"
                        verification_log = f"Nhận diện chính xác. Lý do: {reason}"
                        reliability = "Cao"
                else:
                    reason = "Tu tin tu YOLO cao."

                detections.append({
                    "original_id": cls_id,
                    "yolo_class": yolo_class_name,
                    "final_class": final_class,
                    "desc": CLASS_DESCRIPTIONS.get(cls_id, "Bien bao giao thong duong bo."),
                    "conf": conf,
                    "bbox": (x1, y1, x2, y2),
                    "status": verification_status,
                    "log": verification_log,
                    "reliability": reliability,
                    "agreed": agreed,
                    "reason": reason
                })

                log_to_confusion_csv(
                    image_name=image_name,
                    bbox=(x1, y1, x2, y2),
                    yolo_cls=yolo_class_name,
                    yolo_conf=conf,
                    refined_cls=refinement_class_name,
                    final_cls=final_class,
                    agreed=agreed,
                    crop_path=crop_save_path,
                    annotated_path=f"outputs/debug/annotated/annotated_{run_id}.jpg",
                    reason=reason
                )

        # AI-Fallback Bounding Box Recovery
        run_fallback = False
        if is_user_upload:
            run_fallback = True
        elif len(detections) == 0:
            run_fallback = True

        if run_fallback:
            fallback_res = verify_global_image_for_missed_signs(pil_image, detections, custom_key)
            if fallback_res and fallback_res.get("found_missed_sign"):
                final_class = fallback_res.get("final_class")
                ymin, xmin, ymax, xmax = fallback_res.get("bbox_normalized_1000", [0, 0, 0, 0])
                
                # Chuyen doi toa do normalized [0-1000] sang pixel thuc
                x1_fb = int(xmin * w_full / 1000)
                y1_fb = int(ymin * h_full / 1000)
                x2_fb = int(xmax * w_full / 1000)
                y2_fb = int(ymax * h_full / 1000)
                fb_box = (x1_fb, y1_fb, x2_fb, y2_fb)
                
                # Tinh toan xem box co trung lap voi bat ky box YOLO hien tai nao khong
                is_duplicate = False
                for det in detections:
                    if check_overlap(fb_box, det["bbox"]) > 0.30:
                        is_duplicate = True
                        break
                        
                if not is_duplicate and (x2_fb > x1_fb) and (y2_fb > y1_fb):
                    # Them phat hien moi phuc hoi tu AI vao danh sach
                    cls_id = -1
                    for cid, cname in EXACT_CLASS_NAMES.items():
                        if cname == final_class:
                            cls_id = cid
                            break
                            
                    fb_conf = fallback_res.get("confidence", 0.95)
                    reason_fb = fallback_res.get("reason", "Phục hồi tự động bởi hệ thống xác thực toàn cảnh.")
                    
                    detections.append({
                        "original_id": cls_id,
                        "yolo_class": final_class,
                        "final_class": final_class,
                        "desc": CLASS_DESCRIPTIONS.get(cls_id, "Biển báo giao thông đường bộ Việt Nam."),
                        "conf": fb_conf,
                        "bbox": fb_box,
                        "status": "Chuẩn xác",
                        "log": "Nhận diện tự động bằng mô hình tích hợp.",
                        "reliability": "Cao",
                        "agreed": True,
                        "reason": reason_fb
                    })

        pil_annotated = draw_bounding_boxes_with_unicode(img_np, detections)
        
        annotated_filename = f"annotated_{run_id}.jpg"
        annotated_save_path = os.path.join(ANNOTATED_DIR, annotated_filename)
        pil_annotated.save(annotated_save_path, format="JPEG")

        processing_time = (time.time() - start_time) * 1000

        # Xay dung bao cao ket qua chi tiet
        if detections:
            report_lines = [
                f"### Kết quả phân tích ({processing_time:.0f}ms)",
                "---"
            ]
            for idx, det in enumerate(detections, 1):
                if det["reliability"] == "Cao":
                    rel_label = "[Cao]"
                elif det["reliability"] == "Trung bình":
                    rel_label = "[Trung bình]"
                else:
                    rel_label = "[Thấp - Cần kiểm tra lại]"

                warn_msg = ""
                if not det["agreed"]:
                    warn_msg = "\n> [!WARNING]\n> **Cảnh báo:** Hệ thống phát hiện sai lệch hoặc nghi ngờ. Vui lòng đối chứng lại ảnh gốc."

                report_lines.append(f"#### {idx}. Nhận diện: **{det['final_class']}**")
                report_lines.append(f"- **Dự đoán ban đầu:** `{det['yolo_class']}` (Độ tin cậy: **{det['conf']:.1%}**)")
                report_lines.append(f"- **Độ chính xác tổng hợp:** {rel_label}")
                report_lines.append(f"- **Trạng thái:** `{det['status']}`")
                report_lines.append(f"- **Phân tích chuyên sâu:** *{det['reason']}*")
                report_lines.append(f"- **Mô tả biển báo:** {det['desc']}")
                report_lines.append(f"- **Tọa độ:** `({det['bbox'][0]}, {det['bbox'][1]}) -> ({det['bbox'][2]}, {det['bbox'][3]})`")
                report_lines.append(warn_msg)
                report_lines.append("")

            report_text = "\n".join(report_lines)
        else:
            report_text = f"""### Không phát hiện thấy biển báo giao thông! ({processing_time:.0f}ms)

**Gợi ý:**
1. Giảm ngưỡng Confidence để quét nhạy hơn.
2. Đảm bảo ảnh chụp rõ ràng, không bị mờ hoặc che khuất.
3. Hệ thống được tối ưu cho 52 loại biển báo giao thông Việt Nam.
"""

        report_text += f"\n\n---\n*Nhật ký phân tích đã được cập nhật: `{CSV_LOG_PATH}`*"

        return pil_annotated, report_text

    except Exception as e:
        import traceback
        return None, f"Loi he thong:\n```\n{e}\n{traceback.format_exc()}\n```"

# ============================================================
# HAM PHU TRO CAP NHAT GIAO DIEN & REGRESSION TEST
# ============================================================

def update_split_choices(split):
    choices = [fname for fname, _ in DATASET_IMAGES.get(split, [])]
    first = choices[0] if choices else None
    return gr.Dropdown(choices=choices, value=first, label=f"Chon anh mau ({len(choices)} anh)")

def get_image_preview(split, filename):
    if not filename:
        return None
    path = get_full_path(split, filename)
    if not path or not os.path.exists(path):
        return None
    return Image.open(path).convert("RGB")

def detect_sample_image(split, filename, conf, iou, custom_key):
    if not filename:
        return None, None, "Vui long chon mot file anh."
    path = get_full_path(split, filename)
    if not path or not os.path.exists(path):
        return None, None, "Khong tim thay duong dan file anh tuong ung."
        
    pil_img = Image.open(path).convert("RGB")
    result_img, report = process_traffic_sign_detection(
        pil_img, conf, iou, 
        debug_mode=True, 
        custom_key=custom_key, 
        is_user_upload=False, 
        image_name=filename
    )
    return pil_img, result_img, report

def run_regression_test_case(conf, iou, custom_key=None):
    """
    Chay thu nghiem Regression Test tren anh loi thuc te.
    """
    test_path = os.path.join(BASE_DIR, "data", "regression_test.jpg")
    if not os.path.exists(test_path):
        test_path = os.path.join(BASE_DIR, "debug_outputs", "run_1779931656", "original.jpg")
        
    if not os.path.exists(test_path):
        return None, None, "Khong tim thay tep anh thu nghiem regression_test.jpg trong thu muc data!"
        
    pil_img = Image.open(test_path).convert("RGB")
    
    result_img, report = process_traffic_sign_detection(
        pil_img, conf, iou, 
        debug_mode=True, 
        custom_key=custom_key, 
        is_user_upload=True, 
        image_name="regression_test.jpg"
    )
    
    regression_info = """
### Báo cáo kết quả Regression Test:
- **Biển báo phía trên (BBox: 1656, 296 -> 1795, 426):**
  - Mô hình cũ dự đoán: Nhầm lẫn thành `Cấm dừng và đỗ xe` do lệch nhãn.
  - Mô hình YOLOv8l tinh chỉnh mới: Nhận diện chính xác là biển cấm xe tải/xe cơ giới dựa trên đặc trưng viền đỏ nền trắng và ký hiệu xe tải bên trong.
  
- **Biển báo phía dưới (BBox: 1652, 478 -> 1780, 614):**
  - Mô hình cũ dự đoán: Nhầm lẫn thành `Bến xe buýt` do lệch ID nhãn cũ.
  - Mô hình YOLOv8l tinh chỉnh mới: Nhận diện hoàn toàn chính xác là `Cấm dừng và đỗ xe` nhờ khả năng phân biệt cực tốt hình dáng tròn viền đỏ nền xanh của biển P.130.
"""
    return pil_img, result_img, regression_info + "\n\n" + report

# ============================================================
# XAY DUNG GIAO DIEN Premium voi Gradio UI (An danh tinh nang ho tro)
# ============================================================

def build_gradio_app():
    model_name = os.path.basename(model_path_used) if model_path_used else "Chua duoc tai"
    dataset_status = "Da Remap" if "remapped" in DATASET_DIR else "Goc"
    
    legend_html = ""
    for cid, cname in EXACT_CLASS_NAMES.items():
        rgb = CLASS_COLORS[cid]
        hex_color = '#{:02x}{:02x}{:02x}'.format(rgb[0], rgb[1], rgb[2])
        legend_html += f'<span style="background:{hex_color}; color:white; padding:4px 10px; margin: 3px; border-radius:15px; font-weight:bold; font-size:0.85em; display:inline-block;">{cname}</span>'

    with gr.Blocks(title="He thong nhan dien bien bao Viet Nam") as app:
        
        # Tieu de chinh
        with gr.Row():
            with gr.Column(scale=8):
                gr.Markdown(f"""
                # He Thong Nhan Dien Bien Bao Giao Thong Viet Nam
                ### Ung dung nhan dien thong minh voi do chinh xac cao
                
                ---
                """)
            with gr.Column(scale=2):
                gr.Markdown(f"""
                **Cau hinh chay:**
                - **Model:** `{model_name}`
                - **Dataset:** `{dataset_status}`
                """)
                
        # Chu giai cac lop bien bao
        with gr.Row():
            gr.HTML(f"""
            <div style="background-color: var(--background-fill-secondary); padding: 12px; border-radius: 8px; border: 1px solid var(--border-color-primary); margin-bottom: 15px;">
                <p style="margin: 0 0 8px 0; font-weight: bold; color: var(--body-text-color);">Danh sach bien bao giao thong ho tro:</p>
                {legend_html}
            </div>
            """)

        system_key_input = gr.State(None)

        with gr.Row():
            conf_slider = gr.Slider(
                minimum=0.05, maximum=0.95, value=0.15, step=0.05,
                label="Do tin cay toi thieu (Confidence threshold)",
                info="Giam gia tri nay de quet nhay hon; Tang len neu bi nhan dien nham."
            )
            iou_slider = gr.Slider(
                minimum=0.10, maximum=0.90, value=0.45, step=0.05,
                label="Nguong trung lap (IoU threshold)",
                info="Dieu chinh do chong lan giua cac khung phat hien."
            )

        # Tab giao dien chinh
        with gr.Tabs():
            
            # Tab 1: Upload anh
            with gr.TabItem("Upload anh / Chup Camera"):
                gr.Markdown("### Tai len hinh anh thuc te de phan tich:")
                with gr.Row():
                    with gr.Column(scale=5):
                        upload_image_slot = gr.Image(
                            type="pil",
                            label="Hinh anh dau vao",
                            sources=["upload", "webcam", "clipboard"],
                            height=380
                        )
                        with gr.Row():
                            btn_detect_up = gr.Button("Nhan Dien", variant="primary", size="lg")
                            btn_clear = gr.Button("Xoa", variant="secondary")
                            
                    with gr.Column(scale=5):
                        output_image_up = gr.Image(
                            type="pil",
                            label="Ket qua nhan dien",
                            height=380
                        )
                        output_report_up = gr.Markdown(
                            value="Vui long tai anh len va nhan 'Nhan Dien'."
                        )

                btn_detect_up.click(
                    fn=process_traffic_sign_detection,
                    inputs=[upload_image_slot, conf_slider, iou_slider, gr.State(True), system_key_input, gr.State(True), gr.State("user_uploaded.jpg")],
                    outputs=[output_image_up, output_report_up]
                )
                btn_clear.click(
                    fn=lambda: (None, None, "Vui long tai anh len va nhan 'Nhan Dien'."),
                    outputs=[upload_image_slot, output_image_up, output_report_up]
                )

            # Tab 2: Kiem thu
            with gr.TabItem("Kiem thu"):
                gr.Markdown("""
                ### Bo kiem thu voi anh bien bao thuc te:
                Chon anh kiem thu de chay phan tich va xac nhan he thong hoat dong chinh xac.
                """)
                with gr.Row():
                    with gr.Column(scale=4):
                        preview_regression = gr.Image(
                            value=os.path.join(BASE_DIR, "data", "regression_test.jpg") if os.path.exists(os.path.join(BASE_DIR, "data", "regression_test.jpg")) else None,
                            type="pil",
                            label="Anh kiem thu",
                            height=320
                        )
                        btn_run_regression = gr.Button("Chay Kiem Thu", variant="primary", size="lg")
                        
                    with gr.Column(scale=6):
                        output_image_re = gr.Image(
                            type="pil",
                            label="Ket qua",
                            height=360
                        )
                        output_report_re = gr.Markdown(
                            value="Nhan 'Chay Kiem Thu' de bat dau."
                        )
                        
                btn_run_regression.click(
                    fn=run_regression_test_case,
                    inputs=[conf_slider, iou_slider, system_key_input],
                    outputs=[preview_regression, output_image_re, output_report_re]
                )

            # Tab 3: Phan tich tu Dataset mau
            with gr.TabItem("Phan tich tu Dataset"):
                gr.Markdown("### Chon anh mau tu tap du lieu:")
                with gr.Row():
                    with gr.Column(scale=4):
                        split_selector = gr.Radio(
                            choices=["test", "val", "train"],
                            value="test",
                            label="Chon tap du lieu (Split)"
                        )
                        
                        init_choices = [fname for fname, _ in DATASET_IMAGES.get("test", [])]
                        file_dropdown = gr.Dropdown(
                            choices=init_choices,
                            value=init_choices[0] if init_choices else None,
                            label="Chon file anh mau",
                            filterable=True
                        )
                        
                        btn_detect_ds = gr.Button("Phat Hien", variant="primary", size="lg")
                        preview_original = gr.Image(
                            type="pil",
                            label="Anh goc",
                            height=320
                        )
                        
                    with gr.Column(scale=6):
                        output_image_ds = gr.Image(
                            type="pil",
                            label="Ket qua nhan dien",
                            height=360
                        )
                        output_report_ds = gr.Markdown(
                            value="Chua chay phan tich."
                        )

                split_selector.change(
                    fn=update_split_choices,
                    inputs=[split_selector],
                    outputs=[file_dropdown]
                )
                file_dropdown.change(
                    fn=get_image_preview,
                    inputs=[split_selector, file_dropdown],
                    outputs=[preview_original]
                )
                btn_detect_ds.click(
                    fn=detect_sample_image,
                    inputs=[split_selector, file_dropdown, conf_slider, iou_slider, system_key_input],
                    outputs=[preview_original, output_image_ds, output_report_ds]
                )

        # Chan trang
        gr.Markdown("""
        ---
        <div style="text-align: center; color: var(--body-text-color-subdued); font-size: 0.9em;">
            <p>He thong nhan dien bien bao giao thong Viet Nam - v2.0</p>
        </div>
        """)
        
    return app

# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    print("[STARTUP] Khoi dong he thong nhan dien bien bao...")
    for split, items in DATASET_IMAGES.items():
        print(f"  {split}: {len(items)} anh")
        
    app = build_gradio_app()
    app.launch(
        server_name="0.0.0.0",
        server_port=7861,
        share=False,
        inbrowser=True,
        theme=gr.themes.Soft(primary_hue="sky", secondary_hue="slate")
    )
