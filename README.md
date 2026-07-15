# Codex for DeepSeek 
  
Bridge the OpenAI Responses API used by Codex to the DeepSeek Chat Completions API.  
  
## Features  
  
- **Protocol translation** -- OpenAI Responses API to Chat Completions and back  
- **SSE streaming** -- Proper event types: response.created, output_text.delta, response.completed  
- **Reasoning persistence** -- DeepSeek thinking content saved across multi-turn tool calls  
- **Retry with backoff** -- Exponential backoff + jitter, up to 3 retries  
- **GUI + system tray** -- Toggle V4 Pro / V4 Flash, built-in API key input  
- **CLI mode** -- Any OpenAI-compatible provider via --upstream 
  
## Quick Start  
  
### 1. Install dependencies  
  
```bash  
pip install -r requirements.txt  
```  
  
### 2. Get a DeepSeek API key  
  
Sign up at [platform.deepseek.com](https://platform.deepseek.com) and create an API key.  
  
### 3. Run the proxy  
  
**GUI mode (recommended):**  
  
```bash  
python proxy_gui.py  
```  
  
A purple D icon appears in the system tray. Open the window, paste your DeepSeek API key, pick V4 Pro or V4 Flash.  
  
**CLI mode:**  
  
```bash  
python codex_proxy.py --upstream https://api.deepseek.com  
``` 
  
### 4. Configure Codex  
  
Edit `%C:\Users\Yuri is Master%\\.codex\\config.toml`. The file already exists with other settings -- **append** the following at the end:  
  
```toml  
model_provider = \"deepseek\"  
  
[model_providers.deepseek]  
name = \"DeepSeek\"  
base_url = \"http://127.0.0.1:9090/v1\"  
env_key = \"DEEPSEEK_API_KEY\"  
wire_api = \"responses\"  
request_max_retries = 2  
stream_max_retries = 2  
stream_idle_timeout_ms = 600000  
``` 
  
Then restart Codex. In Settings, select **DeepSeek** as the model provider.  
  
**Critical notes:**  
  
- The section name `[model_providers.deepseek]` must match `model_provider`. Do NOT use `[model_providers.custom]`.  
- Use `127.0.0.1` (not `localhost`).  
- **Append** to the existing file, do not replace it. Removing other sections will break Codex.  
  
**GUI mode:** Fill API key in the proxy window. The `env_key` value does not need to be a real key -- the proxy overrides it.  
  
**CLI mode:** Set the `DEEPSEEK_API_KEY` environment variable to your actual DeepSeek key. The proxy forwards it to DeepSeek transparently. 
  
## Model Selection  
  
**GUI mode:** Codex model setting is ignored. Switch between V4 Pro and V4 Flash from the system tray or proxy window.  
  
**CLI mode:** Codex model name is mapped automatically:  
  
| Codex sends | Actual model |  
|-------------|-------------|  
| gpt-5.4 | deepseek-v4-pro |  
| gpt-5.4-mini | deepseek-v4-flash |  
| gpt-4o | deepseek-v4-pro |  
| gpt-4o-mini | deepseek-v4-flash |  
  
Any unknown `gpt-*` model falls back to `deepseek-v4-pro`. 
  
## Troubleshooting  
  
**Codex still uses ChatGPT after config:**  
  
1. Make sure the section name matches `model_provider` -- `[model_providers.deepseek]`, not `[model_providers.custom]`  
2. Check that `model_provider = \"deepseek\"` is set at the top level  
3. Verify the proxy is running: `curl http://127.0.0.1:9090/v1/models` should return model list  
4. Restart Codex after editing config  
  
**Codex won\'t start after editing config:**  
  
You likely replaced the entire file. Restore from backup and **append** the DeepSeek section instead.  
  
## How It Works  
  
```text  
Codex (Responses API) ---- localhost:9090 ---- DeepSeek (Chat Completions)  
``` 
  
1. Codex sends request in OpenAI Responses API format to `127.0.0.1:9090/v1/responses`  
2. Proxy converts `input` arrays to Chat Completions `messages`  
3. Request forwarded to upstream with exponential-backoff retry  
4. SSE stream repackaged into Responses API event types  
5. DeepSeek `reasoning_content` saved to disk, re-injected on subsequent turns  
  
## CLI Options  
  
```bash  
python codex_proxy.py [--port 9090] [--host 127.0.0.1] [--upstream URL] [--timeout 300]  
```  
  
| Option | Default | Description |  
|--------|---------|-------------|  
| `--port` | 9090 | Listen port |  
| `--host` | 127.0.0.1 | Bind address |  
| `--upstream` | https://api.deepseek.com | Upstream Chat Completions base URL |  
| `--timeout` | 300 | Request timeout in seconds | 
  
## Project Structure  
  
```text  
codex_proxy.py         CLI version, supports any OpenAI-compatible provider  
proxy_gui.py           GUI version with system tray + API key management  
reasoning_store.json   Cached DeepSeek reasoning content (auto-generated)  
proxy_config.json      GUI settings: API key + model preference (auto-generated)  
```  
  
## Supported Providers  
  
Any provider with an OpenAI-compatible Chat Completions endpoint works. Tested with:  
  
- [DeepSeek](https://platform.deepseek.com) -- `--upstream https://api.deepseek.com`  
- [Zhipu GLM](https://open.bigmodel.cn) -- `--upstream https://open.bigmodel.cn/api/paas/v4` 
  
## Build Standalone EXE  
  
```bash  
pip install pyinstaller  
pyinstaller --onefile --windowed --name Codex-Proxy proxy_gui.py  
```  
  
The resulting `dist/Codex-Proxy.exe` bundles Python and all dependencies. Runs on any Windows machine with no installation required.  
  
## License  
  
MIT -- see [LICENSE](LICENSE). 
