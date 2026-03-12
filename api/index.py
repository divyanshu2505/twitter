import sys
import os
import subprocess
from http.server import BaseHTTPRequestHandler

# Add parent directory to path so app.py can be imported
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class handler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.send_header("Content-type", "text/html")
        self.end_headers()
        html = b"""
        <!DOCTYPE html>
        <html>
        <head>
            <meta charset="utf-8">
            <title>AgroAI - Redirecting...</title>
            <meta http-equiv="refresh" content="0; url=https://share.streamlit.io">
            <style>
                body { font-family: Arial, sans-serif; background: #0D0D1A; color: #E2E8F0;
                       display: flex; justify-content: center; align-items: center; height: 100vh; margin: 0; }
                .box { text-align: center; }
                h1 { color: #00C853; }
                p { color: #94A3B8; }
                a { color: #00C853; }
            </style>
        </head>
        <body>
            <div class="box">
                <h1>&#127807; AgroAI</h1>
                <p>Smart Agriculture AI System</p>
                <p>Please run this app using: <code>streamlit run app.py</code></p>
                <p>Or deploy on <a href="https://streamlit.io/cloud" target="_blank">Streamlit Cloud</a> for free hosting.</p>
            </div>
        </body>
        </html>
        """
        self.wfile.write(html)
