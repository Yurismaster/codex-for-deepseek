# Codex Proxy  
  
Bridge OpenAI Responses API to any Chat Completions API. Use DeepSeek, Zhipu GLM, or any OpenAI-compatible model with the Codex desktop app.  
  
## Features  
  
- **Protocol translation** -- Converts OpenAI Responses API to standard Chat Completions API and back, including SSE streaming with proper event types.  
- **Reasoning persistence** -- DeepSeek thinking/reasoning content is saved across multi-turn tool-call sequences, so Codex sees the full reasoning chain.  
- **Retry with backoff** -- Automatic exponential backoff + jitter on 5xx / timeout / connection errors (up to 3 retries).  
- **GUI + system tray** -- Toggle between V4 Pro and V4 Flash from the tray. Built-in API key input, no environment variables needed.  
- **CLI mode** -- Headless mode supports any OpenAI-compatible provider via `--upstream`.  
  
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
  
A purple \"D\" icon appears in your system tray. Right-click to switch models, or open the window to paste your API key.  
  
**CLI mode:**  
  
```bash  
python codex_proxy.py --upstream https://api.deepseek.com  
```  
  
### 4. Configure Codex  
  
In Codex settings, add a custom model provider:  
  
| Setting | Value |  
|---------|-------|  
| base_url | http://localhost:9090/v1 |  
| wire_api | responses |  
| env_key | DEEPSEEK_API_KEY |  
  
**Using the GUI:** Paste your DeepSeek key directly into the GUI window, no environment variable needed. Leave the field empty to fall back to the key from Codex settings.  
  
**Using CLI:** Set the `DEEPSEEK_API_KEY` environment variable or enter it in Codex API Key settings. The proxy forwards it to DeepSeek transparently. 
  
## Model Mapping  
  
| Codex sends | Actual model used |  
|-------------|-------------------|  
| gpt-5.4 | deepseek-v4-pro |  
| gpt-5.4-mini | deepseek-v4-flash |  
| gpt-4o | deepseek-v4-pro |  
| gpt-4o-mini | deepseek-v4-flash |  
  
The GUI ignores Codex model request and uses whichever model you selected (V4 Pro / V4 Flash). The CLI maps models automatically. Any unknown `gpt-*` model falls back to `deepseek-v4-pro`.  
  
## How It Works  
  
```text  
Codex (Responses API) ---- localhost:9090 ---- DeepSeek (Chat Completions)  
```  
  
1. Codex sends a request in OpenAI Responses API format to `localhost:9090/v1/responses`  
2. The proxy converts `input` arrays to Chat Completions `messages`, handling `function_call` / `function_call_output` types  
3. Request is forwarded to the upstream Chat Completions endpoint  
4. SSE stream events are repackaged into Responses API event types (`response.created`, `output_text.delta`, `response.completed`)  
5. DeepSeek `reasoning_content` is saved to disk and re-injected on subsequent turns 
  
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
