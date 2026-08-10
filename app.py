import io
import re
import cv2
import easyocr
import fitz  # PyMuPDF
import numpy as np
import pandas as pd
import streamlit as st
import json
from PIL import Image

st.set_page_config(page_title="Invoice Item Extractor", layout="wide")
st.title("🧾 Complete Invoice Extractor (With Bill No & Date)")

@st.cache_resource
def load_ocr():
    # quantize=True se EasyOCR 50% kam RAM use karega aur Streamlit crash nahi hoga
    return easyocr.Reader(['en'], gpu=False, quantize=True)

reader = load_ocr()

uploaded_file = st.file_uploader("Invoice Image ya PDF Upload Karein", type=["png", "jpg", "jpeg", "pdf"])

def extract_bill_no(full_text):
    """
    Robust Bill / Vch / Invoice Number Extractor.
    Handles extra OCR spaces like 'SH / 236' or 'Vch No . : SH/236'.
    """
    cleaned_text = re.sub(r'\s+', ' ', full_text)

    patterns = [
        # Pattern 1: Match after Vch No / Bill No / Invoice No keywords
        r'(?:vch\s*no\.?|vchno|bill\s*no\.?|billno|invoice\s*no\.?|invoiceno|inv\s*no\.?|invno|pur\s*no\.?|purno|purchase\s*no\.?|voucher\s*no\.?|vocher\s*no\.?|vher\s*no\.?|vchr\s*no\.?|ref\s*no\.?)\s*[\.:#\/-]*\s*([a-zA-Z0-9]+(?:\s*[\/\.-]\s*[a-zA-Z0-9]+)*)',
        # Pattern 2: Fallback for formats like SH/236 or PUR-102
        r'\b([a-zA-Z]{1,5}\s*[\/-]\s*\d{1,6})\b'
    ]

    for pattern in patterns:
        match = re.search(pattern, cleaned_text, re.IGNORECASE)
        if match:
            raw_val = match.group(1).strip()
            # Remove OCR spaces inside slash/hyphen e.g. "SH / 236" -> "SH/236"
            cleaned_val = re.sub(r'\s*([\/\.-])\s*', r'\1', raw_val)
            
            # Avoid invalid keyword matches like "DATE" or "DT"
            if len(cleaned_val) >= 2 and not cleaned_val.lower().startswith(('date', 'dt', 'dated')):
                return cleaned_val.upper()
    return ""

def extract_bill_date(full_text):
    patterns = [
        r'(?:bill\s*date|billdate|invoice\s*date|invoicedate|tax\s*invoice\s*date|inv\s*date|invdate|vocher\s*date|vocherdate|voucher\s*date|voucherdate|vch\s*date|vchdate|vher\s*date|vherdate|vchr\s*date|vchrdate|pur\s*date|purdate|purchase\s*date|purchasedate|bill\s*dt|inv\s*dt|vch\s*dt|vchr\s*dt|voucher\s*dt|dated|date|dt)\s*[\.:#\/-]*\s*(\d{1,2}[\/\.-]\d{1,2}[\/\.-]\d{2,4}|\d{4}[\/\.-]\d{1,2}[\/\.-]\d{1,2})',
        r'\b(\d{1,2}[\/\.-]\d{1,2}[\/\.-]\d{2,4})\b'
    ]
    for pattern in patterns:
        match = re.search(pattern, full_text, re.IGNORECASE)
        if match:
            return match.group(1).strip()
    return ""

def parse_line_data(sr_no, item_desc, hsn_code, qty, rate, total_amt):
    item_desc = re.sub(r'^\d+\s+', '', str(item_desc)).strip()
    hsn_code = re.sub(r'[^\d]', '', str(hsn_code)).strip()
    rate_clean = re.sub(r'[^\d.]', '', str(rate)).strip()
    total_clean = re.sub(r'[^\d.]', '', str(total_amt)).strip()
    qty_clean = re.sub(r'[^\d]', '', str(qty)).strip()

    try:
        r_val = float(rate_clean)
        t_val = float(total_clean)
        if r_val > 0 and t_val > 0:
            calc_qty = int(round(t_val / r_val))
            if abs((calc_qty * r_val) - t_val) < 2.0:
                qty_clean = str(calc_qty)
    except Exception:
        pass

    return {
        'item_id': item_desc,
        'hsn_code': hsn_code if len(hsn_code) >= 4 else "5407",
        'qty': qty_clean,
        'purchase_price': rate_clean,
        'selling_type': 'percent',
        'selling_value': '0',
        'purchase_gst': '5%',
        'total': total_clean
    }

def preprocess_image_for_ocr(pil_img):
    img_np = np.array(pil_img.convert("RGB"))
    img_bgr = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)

    h_orig, w_orig = img_bgr.shape[:2]
    target_w = 1800
    scale = target_w / float(w_orig)
    img_resized = cv2.resize(img_bgr, (target_w, int(h_orig * scale)), interpolation=cv2.INTER_CUBIC)

    gray = cv2.cvtColor(img_resized, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    filtered = cv2.bilateralFilter(enhanced, 5, 75, 75)

    return cv2.cvtColor(filtered, cv2.COLOR_GRAY2BGR)

def extract_items_from_pdf_tables(page):
    extracted_rows = []
    tabs = page.find_tables()
    
    if tabs.tables:
        table_data = tabs[0].extract()
        for row in table_data:
            if not row or len(row) < 5:
                continue
            
            first_cell = str(row[0]).strip() if row[0] else ""
            second_cell = str(row[1]).strip() if len(row) > 1 and row[1] else ""

            if re.match(r'^\d{1,2}$', first_cell) or re.match(r'^\d{1,2}$', second_cell):
                sr_no = first_cell if re.match(r'^\d{1,2}$', first_cell) else second_cell
                item_desc = row[1] if len(row) > 1 and row[1] != sr_no else (row[2] if len(row) > 2 else "")
                hsn, qty, rate, total_amt = "", "", "", ""

                for cell in row:
                    cell_str = str(cell).strip() if cell else ""
                    if re.match(r'^\d{4}$', cell_str):
                        hsn = cell_str
                    elif re.match(r'^\d{1,3}$', cell_str) and cell_str != sr_no and cell_str != hsn:
                        if not qty:
                            qty = cell_str
                    elif re.match(r'^\d{1,3}(?:,\d{3})*\.\d{2}$', cell_str) or re.match(r'^\d+\.\d{2}$', cell_str):
                        if not rate:
                            rate = cell_str
                        else:
                            total_amt = cell_str

                if item_desc and (rate or total_amt):
                    parsed = parse_line_data(sr_no, item_desc, hsn, qty, rate, total_amt)
                    extracted_rows.append(parsed)

    return extracted_rows


if uploaded_file is not None:
    file_bytes = uploaded_file.read()
    is_pdf = uploaded_file.name.lower().endswith('.pdf')
    extracted_rows = []
    full_text_for_header = ""

    if is_pdf:
        doc = fitz.open(stream=file_bytes, filetype="pdf")
        page = doc[0]
        full_text_for_header = page.get_text("text")
        extracted_rows = extract_items_from_pdf_tables(page)
        pix = page.get_pixmap(dpi=200)
        image = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
    else:
        image = Image.open(io.BytesIO(file_bytes))

    st.image(image, caption="Uploaded Invoice Preview", width=450)

    if st.button("Extract Invoice & Table Data"):
        with st.spinner("Processing image/PDF and extracting details..."):
            try:
                if not is_pdf:
                    processed_bgr = preprocess_image_for_ocr(image)
                    results = reader.readtext(processed_bgr)
                    
                    full_text_for_header = " ".join([res[1] for res in results])
                    
                    boxes = []
                    for bbox, text, prob in results:
                        y_center = (bbox[0][1] + bbox[2][1]) / 2
                        x_center = (bbox[0][0] + bbox[1][0]) / 2
                        height = abs(bbox[2][1] - bbox[0][1])
                        boxes.append({
                            'text': text.strip(),
                            'x': x_center,
                            'y': y_center,
                            'h': height
                        })

                    avg_h = np.mean([b['h'] for b in boxes]) if boxes else 20
                    line_tolerance = max(14, avg_h * 0.65)

                    boxes.sort(key=lambda b: b['y'])

                    lines = []
                    curr_line = []
                    last_y = -1

                    for b in boxes:
                        if last_y == -1 or abs(b['y'] - last_y) < line_tolerance:
                            curr_line.append(b)
                        else:
                            curr_line.sort(key=lambda item: item['x'])
                            lines.append(" ".join([item['text'] for item in curr_line]))
                            curr_line = [b]
                        last_y = b['y']

                    if curr_line:
                        curr_line.sort(key=lambda item: item['x'])
                        lines.append(" ".join([item['text'] for item in curr_line]))

                    for line_str in lines:
                        m_sr = re.search(r'\b([1-9]|[1-9][0-9])\b\s+(.*)', line_str)
                        if m_sr:
                            sr_no = m_sr.group(1)
                            rest_str = m_sr.group(2)
                            
                            hsn_m = re.search(r'\b(5407|\d{4})\b', rest_str)
                            if hsn_m:
                                hsn = hsn_m.group(1)
                                parts = rest_str.split(hsn, 1)
                                item_desc = parts[0].strip()
                                after_hsn = parts[1].strip() if len(parts) > 1 else ""

                                after_hsn = after_hsn.replace('O', '0').replace('o', '0')

                                all_nums = re.findall(r'\b\d+(?:\.\d+)?\b|\b\d{1,3}(?:,\d{3})*\.\d{2}\b', after_hsn)
                                floats = [n for n in all_nums if '.' in n]
                                ints = [n for n in all_nums if '.' not in n]

                                qty = ints[0] if ints else ""
                                rate = floats[0] if len(floats) >= 1 else ""
                                total_amt = floats[-1] if len(floats) >= 2 else (floats[0] if floats else "")

                                if item_desc:
                                    parsed = parse_line_data(sr_no, item_desc, hsn, qty, rate, total_amt)
                                    extracted_rows.append(parsed)

                # Header Details Extraction
                extracted_bill_no = extract_bill_no(full_text_for_header)
                extracted_bill_date = extract_bill_date(full_text_for_header)

                # Map bill_no and bill_date inside each item row
                for row in extracted_rows:
                    row['bill_no'] = extracted_bill_no
                    row['bill_date'] = extracted_bill_date

                target_columns = [
                    'bill_no', 'bill_date', 'item_id', 'hsn_code', 'qty',
                    'purchase_price', 'selling_type', 'selling_value',
                    'purchase_gst', 'total'
                ]

                df = pd.DataFrame(extracted_rows, columns=target_columns)

                st.success(f"Successfully Extracted All {len(df)} Items with Bill Header!")
                st.subheader("📊 Extracted Table (Includes Bill No & Date):")
                st.dataframe(df, use_container_width=True)

                st.divider()
                st.subheader("📋 Direct Livewire Import (Copy JSON)")
                
                livewire_payload = {
                    'bill_no': extracted_bill_no,
                    'bill_date': extracted_bill_date,
                    'items': extracted_rows
                }
                
                json_string = json.dumps(livewire_payload, indent=2)
                st.text_area("Livewire loadOcrData() ke liye ye JSON copy karein:", value=json_string, height=220)

                col1, col2 = st.columns(2)
                csv_data = df.to_csv(index=False).encode('utf-8')
                col1.download_button("📥 Download CSV (With Bill No & Date)", data=csv_data, file_name="invoice_items.csv", mime="text/csv")

                output = io.BytesIO()
                with pd.ExcelWriter(output, engine='openpyxl') as writer:
                    df.to_excel(writer, index=False, sheet_name='InvoiceData')
                excel_data = output.getvalue()

                col2.download_button("📥 Download Excel (.xlsx With Bill No & Date)", data=excel_data, file_name="invoice_items.xlsx", mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")

            except Exception as e:
                st.error(f"Error: {str(e)}")
