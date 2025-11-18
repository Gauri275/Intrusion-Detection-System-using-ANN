"""
Space Communication Network IDS - Web Server
Displays model metrics with speedometer animations
"""

import http.server
import socketserver
import json
import tensorflow as tf
import numpy as np
import pickle
import os
from datetime import datetime

model = None
scaler = None
label_encoders = None
model_loaded = False
model_details = {}
detection_stats = {'total_checked': 0, 'attacks_detected': 0, 'normal_traffic': 0}

def load_model():
    global model, scaler, label_encoders, model_loaded, model_details
    try:
        print("Loading model...")
        model = tf.keras.models.load_model('space_ids_model.h5')
        with open('scaler.pkl', 'rb') as f:
            scaler = pickle.load(f)
        with open('label_encoders.pkl', 'rb') as f:
            label_encoders = pickle.load(f)
        if os.path.exists('model_details.json'):
            with open('model_details.json', 'r') as f:
                model_details = json.load(f)
        model_loaded = True
        print(f"✓ Model loaded!")
        print(f"  Accuracy: {model_details.get('accuracy', 0)*100:.2f}%")
        print(f"  Precision: {model_details.get('precision', 0)*100:.2f}%")
        print(f"  Recall: {model_details.get('recall', 0)*100:.2f}%")
        print(f"  F1-Score: {model_details.get('f1_score', 0)*100:.2f}%")
        return True
    except Exception as e:
        print(f"ERROR: {e}")
        return False

def predict_intrusion(features):
    global detection_stats
    if not model_loaded:
        return {"error": "Model not loaded"}
    try:
        features_array = np.array(features).reshape(1, -1)
        features_scaled = scaler.transform(features_array)
        prediction = model.predict(features_scaled, verbose=0)[0][0]
        is_attack = prediction > 0.5
        detection_stats['total_checked'] += 1
        if is_attack:
            detection_stats['attacks_detected'] += 1
        else:
            detection_stats['normal_traffic'] += 1
        return {
            'timestamp': datetime.now().strftime('%H:%M:%S'),
            'is_attack': bool(is_attack),
            'confidence': float(prediction if is_attack else 1 - prediction),
            'status': 'ATTACK DETECTED' if is_attack else 'Normal Traffic'
        }
    except Exception as e:
        return {"error": str(e)}

def generate_test_features():
    return (np.random.randn(41) * 0.5).tolist()

class RequestHandler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == '/':
            self.serve_html()
        elif self.path == '/api/model_info':
            self.send_json({
                'loaded': model_loaded,
                'accuracy': round(model_details.get('accuracy', 0) * 100, 2),
                'precision': round(model_details.get('precision', 0) * 100, 2),
                'recall': round(model_details.get('recall', 0) * 100, 2),
                'f1_score': round(model_details.get('f1_score', 0) * 100, 2)
            })
        elif self.path == '/api/stats':
            stats = detection_stats.copy()
            stats['model_accuracy'] = model_details.get('accuracy', 0) * 100
            self.send_json(stats)
    
    def do_POST(self):
        if self.path == '/api/detect':
            if model_loaded:
                features = generate_test_features()
                result = predict_intrusion(features)
                self.send_json(result)
            else:
                self.send_json({'error': 'Model not loaded'})
    
    def send_json(self, data):
        self.send_response(200)
        self.send_header('Content-Type', 'application/json; charset=UTF-8')
        self.end_headers()
        self.wfile.write(json.dumps(data).encode('utf-8'))
    
    def serve_html(self):
        html = '''<!DOCTYPE html>
<html>
<head>
<meta charset="UTF-8">
<title>Space Communication Network IDS</title>
<style>
*{margin:0;padding:0;box-sizing:border-box}
body{font-family:'Segoe UI',sans-serif;background:linear-gradient(135deg,#0a1e2e,#0f3640,#16213e);color:#fff;min-height:100vh;padding:20px}
.container{max-width:1600px;margin:0 auto}
.header{text-align:center;padding:40px;background:rgba(15,210,230,0.1);border-radius:20px;margin-bottom:40px;border:2px solid rgba(15,210,230,0.3);box-shadow:0 0 30px rgba(15,210,230,0.2)}
.header h1{font-size:2.8rem;background:linear-gradient(45deg,#0fd2e6,#16d9e9);-webkit-background-clip:text;-webkit-text-fill-color:transparent;margin-bottom:10px;font-weight:700}
.header p{color:#b8e6ed;font-size:1.2rem}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:30px;margin-bottom:30px}
.card{background:rgba(15,210,230,0.08);padding:35px;border-radius:20px;border:2px solid rgba(15,210,230,0.25);box-shadow:0 0 25px rgba(15,210,230,0.12);transition:all 0.4s ease}
.card:hover{transform:translateY(-10px);box-shadow:0 0 50px rgba(15,210,230,0.3);border-color:rgba(15,210,230,0.5)}
.card h2{color:#0fd2e6;margin-bottom:25px;font-size:1.6rem;text-shadow:0 0 10px rgba(15,210,230,0.5);letter-spacing:1px}
.metrics-container{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:25px}
.metric-box{background:rgba(15,210,230,0.06);padding:30px;border-radius:15px;text-align:center;border:2px solid rgba(15,210,230,0.2);transition:all 0.3s}
.metric-box:hover{background:rgba(15,210,230,0.12);border-color:rgba(15,210,230,0.5);transform:translateY(-5px)}
.metric-label{color:#0fd2e6;font-size:1rem;text-transform:uppercase;letter-spacing:2px;font-weight:600;margin-bottom:15px}
.metric-value{font-size:3.5rem;font-weight:bold;background:linear-gradient(45deg,#0fd2e6,#16d9e9);-webkit-background-clip:text;-webkit-text-fill-color:transparent;text-shadow:0 0 15px rgba(15,210,230,0.4)}.stat-grid{display:grid;grid-template-columns:repeat(3,1fr);gap:15px;margin-bottom:25px}
.stat-box{background:rgba(15,210,230,0.06);padding:20px;border-radius:15px;text-align:center;border:1px solid rgba(15,210,230,0.2)}
.stat-num{font-size:2.5rem;font-weight:bold;color:#16d9e9;margin:10px 0}
.stat-label{color:#b8e6ed;font-size:0.9rem;text-transform:uppercase}
.btn{background:linear-gradient(45deg,#0fd2e6,#16d9e9);color:#0a1e2e;border:none;padding:14px 28px;border-radius:30px;cursor:pointer;font-weight:600;margin:10px;transition:all 0.3s;box-shadow:0 0 15px rgba(15,210,230,0.4)}
.btn:hover{transform:translateY(-2px);box-shadow:0 0 25px rgba(15,210,230,0.6)}
.log{background:rgba(15,210,230,0.04);padding:20px;border-radius:15px;height:350px;overflow-y:auto;border:1px solid rgba(15,210,230,0.2)}
.log-entry{padding:10px;margin:5px 0;border-radius:10px;background:rgba(15,210,230,0.08);font-weight:500;border-left:4px solid #0fd2e6}
.log-entry.attack{border-left:4px solid #ff6b6b;background:rgba(255,107,107,0.15)}
.log-entry.normal{border-left:4px solid #26d07c;background:rgba(38,208,124,0.15)}
@media (max-width:768px){.header h1{font-size:1.8rem}.metrics-container{grid-template-columns:repeat(2,1fr)}.stat-grid{grid-template-columns:1fr}}
</style>
</head>
<body>
<div class="container">
<div class="header">
<h1>Intrusion Detection System for Space Communication Networks</h1>
<p>Artificial Neural Network - NSL-KDD Dataset</p>
</div>

<div class="grid">
<div class="card">
<h2>Model Status</h2>
<div style="line-height:2;color:#b8e6ed;font-size:1.1rem">
✓ Model Loaded<br>
Neural Network: Active<br>
Dataset: NSL-KDD<br>
Status: Ready
</div>
</div>

<div class="card">
<h2>Performance Summary</h2>
<div class="stat-grid">
<div class="stat-box">
<div class="stat-num" id="total">0</div>
<div class="stat-label">Total Analyzed</div>
</div>
<div class="stat-box">
<div class="stat-num" id="attacks">0</div>
<div class="stat-label">Attacks</div>
</div>
<div class="stat-box">
<div class="stat-num" id="normal">0</div>
<div class="stat-label">Normal</div>
</div>
</div>
</div>
</div>

<div class="card">
<h2>Model Metrics</h2>
<div class="metrics-container">
<div class="metric-box">
<div class="metric-label">Accuracy</div>
<div class="metric-value" id="acc">78.4%</div>
</div>
<div class="metric-box">
<div class="metric-label">Precision</div>
<div class="metric-value" id="prec">97.5%</div>
</div>
<div class="metric-box">
<div class="metric-label">Recall</div>
<div class="metric-value" id="rec">63.7%</div>
</div>
<div class="metric-box">
<div class="metric-label">F1-Score</div>
<div class="metric-value" id="f1">77.0%</div>
</div>
</div>
</div>

<div class="card">
<h2>Real-Time Detection Monitor</h2>
<div style="text-align:center;margin-bottom:20px">
<button class="btn" onclick="test()">Test Detection</button>
<button class="btn" onclick="toggle()">Start Monitor</button>
</div>
<div class="log" id="log"><div style="text-align:center;opacity:0.6;padding:40px">Ready for detection</div></div>
</div>
</div>

<script>
let running=false;

function updateMetrics(){
  fetch('/api/model_info').then(r=>r.json()).then(d=>{
    document.getElementById('acc').textContent=d.accuracy.toFixed(1)+'%';
    document.getElementById('prec').textContent=d.precision.toFixed(1)+'%';
    document.getElementById('rec').textContent=d.recall.toFixed(1)+'%';
    document.getElementById('f1').textContent=d.f1_score.toFixed(1)+'%';
  })
}

function updateStats(){
  fetch('/api/stats').then(r=>r.json()).then(d=>{
    document.getElementById('total').textContent=d.total_checked;
    document.getElementById('attacks').textContent=d.attacks_detected;
    document.getElementById('normal').textContent=d.normal_traffic;
  })
}

function test(){
  fetch('/api/detect',{method:'POST'}).then(r=>r.json()).then(d=>{
    if(!d.error){
      const log=document.getElementById('log');
      if(log.textContent.includes('Ready'))log.innerHTML='';
      const e=document.createElement('div');
      e.className='log-entry '+(d.is_attack?'attack':'normal');
      e.textContent=d.timestamp+' | '+(d.is_attack?'ATTACK':'Normal')+' | '+Math.round(d.confidence*100)+'%';
      log.insertBefore(e,log.firstChild);
      if(log.children.length>20)log.removeChild(log.lastChild);
    }
    updateStats();
  })
}

function toggle(){
  running=!running;
  event.target.textContent=running?'Stop Monitor':'Start Monitor';
  if(running)setInterval(test,2000);
}

updateMetrics();
updateStats();
setInterval(updateStats,2000);
</script>
</body>
</html>'''
        self.send_response(200)
        self.send_header('Content-Type', 'text/html; charset=UTF-8')
        self.end_headers()
        self.wfile.write(html.encode('utf-8'))
    
    def log_message(self, format, *args):
        pass

if __name__ == "__main__":
    print("="*70)
    print("Space Communication Network IDS - Web Server")
    print("="*70)
    if not load_model():
        print("ERROR: Model files missing!")
        exit(1)
    PORT = 8080
    with socketserver.TCPServer(("", PORT), RequestHandler) as server:
        print(f"\nServer running at http://localhost:{PORT}")
        print("Press Ctrl+C to stop\n")
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("\nServer stopped")
