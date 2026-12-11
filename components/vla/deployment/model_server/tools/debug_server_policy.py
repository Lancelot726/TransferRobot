"""Transport smoke test for the pi0.5 policy server."""

import argparse
import logging

import numpy as np

from tools.websocket_policy_client import WebsocketClientPolicy


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="WebSocket policy client smoke test")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=10093)
    parser.add_argument("--api_key", default="")
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--log_level", default="INFO")
    return parser


def main() -> None:
    args = build_argparser().parse_args()
    logging.basicConfig(level=getattr(logging, args.log_level.upper(), logging.INFO), force=True)
    client = WebsocketClientPolicy(host=args.host, port=args.port, api_key=(args.api_key or None))
    logging.info("Connected. Server metadata: %s", client.get_server_metadata())
    image = np.zeros((224, 224, 3), dtype=np.uint8)
    query = {
        "examples": [{"image": [image, image], "lang": "pick up the object"}],
        "do_sample": False,
        "use_ddim": True,
        "num_ddim_steps": args.steps,
    }
    response = client.predict_action(query)
    actions = np.asarray(response["data"]["normalized_actions"])
    logging.info("Action chunk: %s", actions.shape)
    client.close()


if __name__ == "__main__":
    main()
