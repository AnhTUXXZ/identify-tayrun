from flask import Flask, render_template, request, jsonify
import cv2
import numpy as np
import base64
from core_.vision_processor import VisionProcessor

app = Flask(__name__)
processor = VisionProcessor()

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/process_frame', methods=['POST'])
def process_frame():
    try:
        data = request.json
        if not data or 'image' not in data:
            return jsonify({'status': 'error', 'message': 'Không có dữ liệu ảnh'})

        # Xử lý Base64 an toàn hơn
        img_string = data['image']
        if ',' in img_string:
            image_data = img_string.split(',')[1]
        else:
            image_data = img_string

        if not image_data:
            return jsonify({'status': 'error', 'message': 'Chuỗi Base64 trống'})

        # Giải mã ảnh
        img_bytes = base64.b64decode(image_data)
        np_arr = np.frombuffer(img_bytes, np.uint8)
        frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        
        if frame is None or frame.size == 0:
            return jsonify({'status': 'error', 'message': 'Không thể đọc được khung hình'})

        # Xử lý AI
        processed_frame = processor.process_frame(frame)
        
        # Nén và trả về
        _, buffer = cv2.imencode('.jpg', processed_frame)
        response_base64 = base64.b64encode(buffer).decode('utf-8')
        
        return jsonify({
            'status': 'success', 
            'image': 'data:image/jpeg;base64,' + response_base64
        })
    except Exception as e:
        print(f"Lỗi Backend: {str(e)}")
        return jsonify({'status': 'error', 'message': str(e)})

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=False)