#!/bin/bash
# start.sh
# Run the application (Both bot and streamlit)

# Start bot in the background
python3 bot.py &

# Start streamlit in the foreground
exec streamlit run app.py --server.port="${PORT:-7860}" --server.address="0.0.0.0"
