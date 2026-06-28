import threading
import os
import time
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import StreamingResponse
from nodes import RealYOLOInferenceNode, ObjectTrackingNode, CodespaceStreamingNode, CentroidTrackingStrategy, OverlapTrackingStrategy, StreamBuffer
from pipeline import VideoAnalyticsPipeline

app = FastAPI(title="Codespaces Video Analytics Hub")

tracking_node = ObjectTrackingNode(strategy=CentroidTrackingStrategy())
pipeline_instance = None
pipeline_thread = None
UPLOAD_DIR = "uploaded_videos"
os.makedirs(UPLOAD_DIR, exist_ok=True)

@app.post("/start")
async def start_pipeline(file: UploadFile = File(...), mode: str = Form("centroid")):
    global pipeline_instance, pipeline_thread
    
    if pipeline_instance is not None:
        raise HTTPException(status_code=400, detail="Pipeline is already running.")
    
    video_path = os.path.join(UPLOAD_DIR, file.filename)
    with open(video_path, "wb") as buffer:
        buffer.write(await file.read())
        
    if mode.lower() == "overlap":
        tracking_node.set_strategy(OverlapTrackingStrategy())
    else:
        tracking_node.set_strategy(CentroidTrackingStrategy())

    ai_node = RealYOLOInferenceNode()
    stream_node = CodespaceStreamingNode()
    ai_node.set_next(tracking_node).set_next(stream_node)
    
    pipeline_instance = VideoAnalyticsPipeline(source_path=video_path, entry_node=ai_node)
    
    pipeline_thread = threading.Thread(target=pipeline_instance.start)
    pipeline_thread.start()
    
    return {"status": "Processing started", "stream_url": "/video-feed"}

def frame_generator():
    """Generates a continuous multipart HTTP JPEG data stream for the browser."""
    while True:
        if StreamBuffer.latest_jpeg is not None:
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + StreamBuffer.latest_jpeg + b'\r\n')
        time.sleep(0.03)

@app.get("/video-feed")
def video_feed():
    """Endpoint to view the live processed video frames."""
    return StreamingResponse(frame_generator(), media_type="multipart/x-mixed-replace; boundary=frame")

@app.post("/switch-strategy")
def switch_strategy(mode: str):
    if mode.lower() == "centroid":
        tracking_node.set_strategy(CentroidTrackingStrategy())
    elif mode.lower() == "overlap":
        tracking_node.set_strategy(OverlapTrackingStrategy())
    return {"status": f"Swapped tracking model strategy to {mode}"}

@app.post("/stop")
def stop_pipeline():
    global pipeline_instance, pipeline_thread
    if pipeline_instance is None:
        return {"status": "No active pipeline running."}
        
    pipeline_instance.stop()
    pipeline_thread.join()
    pipeline_instance = None
    pipeline_thread = None
    StreamBuffer.latest_jpeg = None
    return {"status": "Pipeline stopped successfully."}