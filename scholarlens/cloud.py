"""云端模型调用，凭证仅从服务端环境读取。"""

import os

import httpx


MODEL = "gpt-6.2-astra"
ENDPOINT = "https://sub2.okai.la/v1/chat/completions"


class CloudError(RuntimeError):
    """可安全显示给用户的云端错误。"""


def configured():
    return bool(os.getenv("OKAI_API_KEY", "").strip())


def complete(client, instruction, data, *, json_mode=False):
    key = os.getenv("OKAI_API_KEY", "").strip()
    if not key:
        raise ValueError("请在项目根目录的 .env 中设置 OKAI_API_KEY 并重启服务")
    payload = {"model": MODEL, "messages": [
        {"role": "system", "content": instruction},
        {"role": "user", "content": data},
    ]}
    if json_mode:
        payload["response_format"] = {"type": "json_object"}
    try:
        response = client.post(
            ENDPOINT,
            headers={"Authorization": f"Bearer {key}"},
            json=payload,
        )
        response.raise_for_status()
        content = response.json()["choices"][0]["message"]["content"]
        if not isinstance(content, str) or not content.strip():
            raise ValueError("empty completion")
        return content.strip()
    except httpx.HTTPStatusError as error:
        if error.response.status_code == 403 and "All available accounts exhausted" in error.response.text:
            raise CloudError("云端服务的可用账号已耗尽，请稍后重试") from None
        raise CloudError(f"云端模型请求失败（HTTP {error.response.status_code}）") from None
    except (httpx.HTTPError, ValueError, KeyError, IndexError, TypeError):
        raise CloudError("云端模型连接失败或返回内容无效") from None
