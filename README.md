# 🎙️ 多智能体辩论系统

基于 **Streamlit + LangChain + DeepSeek API** 构建的多智能体辩论平台。输入任意话题，三个 AI 角色（正方、反方、裁判）自动展开一场精彩辩论，最终由裁判给出公正裁决。

---

## 🎭 系统角色

| 角色 | 图标 | 职责 |
|------|------|------|
| **正方** | 🟢 | 提出 3 个支持话题的有力观点 |
| **反方** | 🔴 | 提出 3 个反对话题的有力观点 |
| **裁判** | ⚖️ | 综合双方观点，给出总结并推荐立场（支持/反对/中立） |

---

## 🚀 本地运行

### 1. 克隆项目并进入目录

```bash
cd multi_agent_debate
```

### 2. 安装依赖

```bash
pip install -r requirements.txt
```

### 3. 配置环境变量

将 `.env.example` 重命名为 `.env`，并填入你的 DeepSeek API Key：

```bash
# Windows
copy .env.example .env

# macOS / Linux
cp .env.example .env
```

然后编辑 `.env` 文件：

```env
DEEPSEEK_API_KEY=sk-xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
```

### 4. 启动应用

```bash
streamlit run app.py
```

浏览器访问 `http://localhost:8501` 即可使用。

---

## ☁️ 部署到 Streamlit Cloud

### 第一步：申请 DeepSeek API Key

1. 打开 [DeepSeek 开放平台](https://platform.deepseek.com/)
2. 注册 / 登录账号
3. 进入 [API Keys 页面](https://platform.deepseek.com/api_keys)
4. 点击「创建 API Key」，复制生成的 Key（格式为 `sk-xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx`）
5. **注意**：API 调用需要充值余额，请确保账户有足够额度

### 第二步：上传代码到 GitHub

1. 在 GitHub 创建一个**公开仓库**
2. 将本项目所有文件推送到该仓库：

```bash
git init
git add .
git commit -m "初始提交：多智能体辩论系统"
git remote add origin https://github.com/你的用户名/你的仓库名.git
git branch -M main
git push -u origin main
```

### 第三步：在 Streamlit Cloud 部署

1. 打开 [Streamlit Cloud](https://share.streamlit.io/)
2. 使用 GitHub 账号登录
3. 点击右上角 **New app** → **From existing repo**
4. 选择你的仓库、分支（main）和入口文件（`app.py`）
5. 点击 **Advanced settings…**

### 第四步：配置 Secrets

在 Streamlit Cloud 的应用设置页面：

1. 进入 **Settings** → **Secrets**
2. 添加以下内容（注意格式为 TOML）：

```toml
DEEPSEEK_API_KEY = "sk-xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx"
```

3. 点击 **Save**

> ⚠️ **重要**：如果你的仓库是公开的，务必在 `.gitignore` 中添加 `.env` 文件，防止 API Key 泄露！

### 第五步：启动应用

点击 **Deploy!** 按钮，等待部署完成。部署成功后，你将获得一个公开访问链接（格式为 `https://你的应用名.streamlit.app`）。

---

## 📁 项目结构

```
multi_agent_debate/
├── app.py              # 主程序（Streamlit UI + 多智能体逻辑）
├── requirements.txt    # Python 依赖列表
├── .env.example        # 环境变量示例文件
├── .env                # 本地环境变量（不提交到 Git）
└── README.md           # 项目说明文档
```

---

## 🔧 技术栈

| 层级 | 技术 |
|------|------|
| UI 框架 | Streamlit |
| 智能体编排 | LangChain |
| 大语言模型 | DeepSeek Chat（`deepseek-chat`） |
| 配置管理 | python-dotenv |

---

## ❓ 常见问题

### Q: 出现 `KeyError: 'DEEPSEEK_API_KEY'` 错误？

A: 请检查：
- 本地运行时：`.env` 文件是否存在且包含正确的 API Key
- Streamlit Cloud 运行时：Settings → Secrets 中是否已配置 `DEEPSEEK_API_KEY`

### Q: API 调用返回错误？

A: 可能的原因：
1. API Key 不正确或已过期
2. 账户余额不足（DeepSeek 按量计费）
3. 网络连接不稳定
4. API 服务临时不可用

### Q: 如何进行连续辩论？

A: 每一轮辩论结束后，直接在底部输入框输入新话题，点击「开始辩论」即可。历史辩论记录会自动保留在页面下方。
