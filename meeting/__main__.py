import argparse
import webbrowser
from pathlib import Path

from .server import Server
from .session import Session
from .speakers import load_model
from .storage import Vault


def main():
    parser = argparse.ArgumentParser(description="本地会议记录")
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--wav", type=Path)
    parser.add_argument("--vosk", type=Path)
    parser.add_argument("--mlx", type=Path)
    args = parser.parse_args()
    vault = Vault(Path.home() / "Library/Application Support/VoiceprintMeeting")
    session = Session(vault, load_model(), wav=args.wav, vosk=args.vosk, mlx=args.mlx)
    with Server(session, args.port) as server:
        print("本地会议服务已启动。按 Ctrl+C 结束。")
        if not webbrowser.open(server.origin + "/#token=" + server.token):
            raise SystemExit("无法打开默认浏览器")
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
