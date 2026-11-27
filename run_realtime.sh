#!/usr/bin/env bash
# Mở 2 cửa sổ Terminal Ubuntu (ptyxis): muselsl stream và realtime_classify.py
# "trap : INT": Ctrl+C chỉ dừng chương trình, không đóng cửa sổ
cd "$(dirname "$(readlink -f "$0")")" || exit 1

ptyxis --new-window -d "$PWD" -- bash -c 'trap : INT; "$HOME/.local/bin/muselsl" stream --backend bleak; exec bash'
echo "Chờ Muse2 kết nối (15s)..."
sleep 30   # realtime chỉ tìm stream trong 10s; tăng nếu Muse2 kết nối chậm
ptyxis --new-window -d "$PWD" -- bash -c 'trap : INT; source venv/bin/activate; python realtime_classify.py; exec bash --rcfile <(echo "source ~/.bashrc; source venv/bin/activate")'
