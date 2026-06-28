# Detection_using_YOLOv8

# 1. Install the requirements
pip install -r requirements.txt

# 2. Boot up your server
uvicorn main:app --host 0.0.0.0 --port 8000

# 3. open port 8000 with /video-feed. keep it open.
# 4. open port 8000 with /docs
# 5. upload video on /start
# 6. check rendendered frames on port /video-feed
