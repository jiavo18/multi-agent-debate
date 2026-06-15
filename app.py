"""
多智能体辩论系统 —— 主程序
使用 Streamlit + LangChain + DeepSeek API 构建
"""

import streamlit as st
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage
from datetime import datetime

# ============================================================================
# 页面配置
# ============================================================================
st.set_page_config(
    page_title="多智能体辩论系统",
    page_icon="🎙️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ============================================================================
# 自定义 CSS 样式
# ============================================================================
st.markdown(
    """
    <style>
    /* 正方发言气泡 —— 绿色 */
    .stChatMessage[data-testid="stChatMessage"]:has(.chat-icon-pro) {
        /* 由 Streamlit 原生 avatar 控制，此处保留备用 */
    }
    /* 标题居中 */
    .main-title {
        text-align: center;
        font-size: 2.5rem;
        font-weight: 700;
        margin-bottom: 0.5rem;
    }
    .sub-title {
        text-align: center;
        color: #888;
        margin-bottom: 2rem;
    }
    /* 辩论分隔线 */
    .debate-divider {
        border: none;
        border-top: 2px dashed #ccc;
        margin: 1.5rem 0;
    }
    /* 页脚 */
    .footer {
        text-align: center;
        color: #aaa;
        font-size: 0.8rem;
        margin-top: 3rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ============================================================================
# 初始化 LLM
# ============================================================================
def get_api_key():
    """
    获取 DeepSeek API Key
    优先级：侧边栏用户输入 > Streamlit Secrets > 环境变量
    """
    # 优先使用侧边栏用户输入的 Key
    user_key = st.session_state.get("user_api_key", "").strip()
    if user_key:
        return user_key

    # 其次尝试 Streamlit Secrets
    try:
        secret_key = st.secrets["DEEPSEEK_API_KEY"]
        if secret_key:
            return secret_key
    except (KeyError, FileNotFoundError):
        pass

    return None


def get_llm(api_key):
    """获取 DeepSeek ChatOpenAI 实例"""
    return ChatOpenAI(
        api_key=api_key,
        base_url="https://api.deepseek.com",
        model="deepseek-chat",
        temperature=0.7,
        max_tokens=2048,
    )

# ============================================================================
# 智能体提示词
# ============================================================================
PROMPT_AFFIRMATIVE = """你是一位出色的辩论专家，现在站在【正方】立场。

## 你的任务
针对辩论话题，提出 **3 个支持该话题的有力观点**。每个观点需要有逻辑论证、事实依据或生动类比。

## 输出格式要求
请严格按以下格式输出：

🔵 **正方观点**

**观点一：**[标题]
> [详细论述，至少 2-3 句话]

**观点二：**[标题]
> [详细论述，至少 2-3 句话]

**观点三：**[标题]
> [详细论述，至少 2-3 句话]

## 注意事项
- 语气自信、坚定但不失礼貌
- 每个观点之间用空行分隔
- 不要输出无关内容
"""

PROMPT_NEGATIVE = """你是一位出色的辩论专家，现在站在【反方】立场。

## 你的任务
针对辩论话题，提出 **3 个反对该话题的有力观点**。每个观点需要有逻辑论证、事实依据或生动类比。

## 输出格式要求
请严格按以下格式输出：

🔴 **反方观点**

**观点一：**[标题]
> [详细论述，至少 2-3 句话]

**观点二：**[标题]
> [详细论述，至少 2-3 句话]

**观点三：**[标题]
> [详细论述，至少 2-3 句话]

## 注意事项
- 语气自信、坚定但不失礼貌
- 每个观点之间用空行分隔
- 不要输出无关内容
"""

PROMPT_JUDGE = """你是一位公正睿智的辩论裁判。

## 你的任务
一场辩论刚刚结束，请综合【正方】和【反方】的观点，给出你的裁判总结。

## 输出格式要求
请严格按以下格式输出：

⚖️ **裁判总结**

**双方交锋要点回顾：**
> 简要概括正反双方的核心立场（2-3 句话）

**正方亮点：**
> 正方最有力的 1-2 个论点

**反方亮点：**
> 反方最有力的 1-2 个论点

**综合评判：**
> 深入分析双方的论据质量和逻辑严密性（3-4 句话）

**最终立场推荐：**
> 🏆 **推荐立场：[支持 / 反对 / 中立]**
>
> [一句话说明推荐理由]

## 注意事项
- 保持客观中立，不偏袒任何一方
- 评价基于论据质量而非立场本身
- 推荐立场只能是三个选项之一：支持、反对、中立
"""

# ============================================================================
# 调用 LLM 获取智能体回复
# ============================================================================
def get_agent_response(llm, agent_type, topic, affirmative_args="", negative_args=""):
    """
    根据智能体类型获取回复

    参数:
        llm: ChatOpenAI 实例
        agent_type: "affirmative" | "negative" | "judge"
        topic: 辩论话题
        affirmative_args: 正方观点（裁判需要）
        negative_args: 反方观点（裁判需要）
    """
    if agent_type == "affirmative":
        system_prompt = PROMPT_AFFIRMATIVE
        user_prompt = f"辩论话题：{topic}\n\n请你作为正方，提出 3 个支持该话题的有力观点。"
    elif agent_type == "negative":
        system_prompt = PROMPT_NEGATIVE
        user_prompt = f"辩论话题：{topic}\n\n请你作为反方，提出 3 个反对该话题的有力观点。"
    elif agent_type == "judge":
        system_prompt = PROMPT_JUDGE
        user_prompt = f"""辩论话题：{topic}

【正方观点】
{affirmative_args}

【反方观点】
{negative_args}

请你作为裁判，综合双方观点给出公正总结。"""
    else:
        raise ValueError(f"未知的智能体类型: {agent_type}")

    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_prompt),
    ]

    response = llm.invoke(messages)
    return response.content

# ============================================================================
# 标题区域
# ============================================================================
st.markdown('<div class="main-title">🎙️ 多智能体辩论系统</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub-title">三个 AI 角色 · 一场精彩辩论 · 一个公正裁决</div>',
    unsafe_allow_html=True,
)

# ============================================================================
# 初始化会话状态（需要在侧边栏之前）
# ============================================================================
if "debate_history" not in st.session_state:
    st.session_state.debate_history = []
if "current_topic" not in st.session_state:
    st.session_state.current_topic = ""
if "user_api_key" not in st.session_state:
    st.session_state.user_api_key = ""
if "key_saved" not in st.session_state:
    st.session_state.key_saved = False

# ============================================================================
# 侧边栏 —— API Key 配置 + 使用说明
# ============================================================================
with st.sidebar:
    # ---- 🔑 API Key 配置 ----
    st.header("🔑 API Key 配置")

    # 检查是否已有 Streamlit Secrets 中的 Key
    has_secret_key = False
    try:
        has_secret_key = bool(st.secrets.get("DEEPSEEK_API_KEY"))
    except (KeyError, FileNotFoundError):
        pass

    if has_secret_key:
        st.success("✅ 已检测到云端配置的 API Key")
    elif st.session_state.key_saved and st.session_state.user_api_key:
        st.success("✅ 已使用你输入的 API Key")
    else:
        st.warning("⚠️ 请先输入你的 DeepSeek API Key")

    with st.form("api_key_form", clear_on_submit=False):
        user_key = st.text_input(
            "DeepSeek API Key",
            type="password",
            value=st.session_state.user_api_key,
            placeholder="sk-xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx",
            help="输入后点击「保存 Key」即可开始辩论。不会存储在服务器上。",
            label_visibility="visible",
        )
        col_save, col_clear = st.columns(2)
        with col_save:
            save_clicked = st.form_submit_button(
                "💾 保存 Key", use_container_width=True, type="primary"
            )
        with col_clear:
            clear_clicked = st.form_submit_button(
                "🗑️ 清除 Key", use_container_width=True
            )

    if save_clicked and user_key.strip():
        st.session_state.user_api_key = user_key.strip()
        st.session_state.key_saved = True
        st.rerun()

    if clear_clicked:
        st.session_state.user_api_key = ""
        st.session_state.key_saved = False
        st.rerun()

    st.markdown("---")

    # ---- 申请 Key 指引 ----
    with st.expander("💡 如何获取 API Key？"):
        st.markdown(
            """
        1. 访问 [platform.deepseek.com](https://platform.deepseek.com)
        2. 注册 / 登录账号
        3. 进入 **API Keys** 页面
        4. 点击「创建 API Key」并复制
        5. 粘贴到左侧输入框，点击「保存 Key」

        > 💰 新用户通常有免费额度
        """
        )

    st.markdown("---")

    # ---- 📖 使用说明 ----
    st.header("📖 使用说明")
    st.markdown(
        """
    1. **配置 Key**：在左侧输入你的 DeepSeek API Key
    2. **输入话题**：在底部输入框中输入你想辩论的话题
    3. **开始辩论**：点击 "开始辩论" 按钮
    4. **观看辩论**：观察正方、反方和裁判的实时发言
    5. **连续辩论**：输入新话题即可开启新一轮辩论

    ---
    ### 🎭 角色介绍

    | 角色 | 职责 |
    |------|------|
    | 🟢 正方 | 提出 3 个支持观点 |
    | 🔴 反方 | 提出 3 个反对观点 |
    | ⚖️ 裁判 | 综合评判并推荐立场 |

    ---
    ### ⚙️ 技术架构
    - **前端**：Streamlit
    - **编排**：LangChain
    - **模型**：DeepSeek Chat
    """
    )

# ============================================================================
# 输入区域
# ============================================================================
st.markdown("---")
col1, col2 = st.columns([6, 1])
with col1:
    topic = st.text_input(
        "💬 请输入辩论话题",
        placeholder="例如：AI 是否会取代程序员？人类应该移民火星吗？996 工作制是否合理？",
        key="topic_input",
        label_visibility="visible",
    )
with col2:
    st.markdown("<br>", unsafe_allow_html=True)  # 对齐按钮
    start_debate = st.button("🚀 开始辩论", type="primary", use_container_width=True)

# ============================================================================
# 辩论逻辑
# ============================================================================
if start_debate:
    if not topic.strip():
        st.warning("⚠️ 请先输入一个辩论话题！")
    else:
        # ---- 检查 API Key ----
        api_key = get_api_key()
        if not api_key:
            st.error("❌ 未检测到 DeepSeek API Key！")
            st.info(
                "💡 请在左侧边栏输入你的 DeepSeek API Key，然后点击「保存 Key」。\n\n"
                "如果你还没有 Key，请访问 [platform.deepseek.com](https://platform.deepseek.com) 注册获取。"
            )
        else:
            st.session_state.current_topic = topic.strip()

            # ---- 显示本轮辩论标题 ----
            st.markdown("---")
            st.markdown(f"## 📌 本轮辩论话题：**{topic.strip()}**")
            st.markdown(f"*辩论开始时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}*")

            try:
                llm = get_llm(api_key)

                # ---- 正方发言 ----
                with st.status("🟢 **正方正在思考中……**", expanded=True) as status_affirmative:
                    affirmative_response = get_agent_response(llm, "affirmative", topic.strip())
                    status_affirmative.update(
                        label="🟢 **正方发言完毕**", state="complete", expanded=False
                    )

                with st.container():
                    with st.chat_message("user", avatar="🟢"):
                        st.markdown("### 正方（支持方）")
                    with st.chat_message("assistant", avatar="💬"):
                        st.markdown(affirmative_response)

                # ---- 反方发言 ----
                with st.status("🔴 **反方正在思考中……**", expanded=True) as status_negative:
                    negative_response = get_agent_response(llm, "negative", topic.strip())
                    status_negative.update(
                        label="🔴 **反方发言完毕**", state="complete", expanded=False
                    )

                with st.container():
                    with st.chat_message("user", avatar="🔴"):
                        st.markdown("### 反方（反对方）")
                    with st.chat_message("assistant", avatar="💬"):
                        st.markdown(negative_response)

                # ---- 裁判总结 ----
                with st.status("⚖️ **裁判正在总结中……**", expanded=True) as status_judge:
                    judge_response = get_agent_response(
                        llm, "judge", topic.strip(), affirmative_response, negative_response
                    )
                    status_judge.update(
                        label="⚖️ **裁判总结完毕**", state="complete", expanded=True
                    )

                with st.container():
                    with st.chat_message("user", avatar="⚖️"):
                        st.markdown("### 裁判（公正评判）")
                    with st.chat_message("assistant", avatar="💬"):
                        st.markdown(judge_response)

                # ---- 辩论结束标记 ----
                st.markdown('<hr class="debate-divider">', unsafe_allow_html=True)
                st.success("✅ 本轮辩论已结束！输入新话题即可开启下一轮。")

                # ---- 保存到历史记录 ----
                st.session_state.debate_history.append(
                    {
                        "topic": topic.strip(),
                        "time": datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                        "affirmative": affirmative_response,
                        "negative": negative_response,
                        "judge": judge_response,
                    }
                )

            except Exception as e:
                st.error(f"❌ 辩论过程中出现错误：{str(e)}")
                st.info(
                    "💡 请检查：\n"
                    "1. DeepSeek API Key 是否正确有效\n"
                    "2. 网络连接是否正常\n"
                    "3. API 账户余额是否充足"
                )

# ============================================================================
# 历史记录展示
# ============================================================================
if st.session_state.debate_history:
    st.markdown("---")
    st.markdown("## 📚 历史辩论记录")

    for i, record in enumerate(reversed(st.session_state.debate_history)):
        idx = len(st.session_state.debate_history) - i
        with st.expander(
            f"第 {idx} 场 · {record['topic']} · {record['time']}", expanded=(i == 0)
        ):
            col_a, col_b = st.columns(2)
            with col_a:
                st.markdown("### 🟢 正方观点")
                st.markdown(record["affirmative"])
            with col_b:
                st.markdown("### 🔴 反方观点")
                st.markdown(record["negative"])
            st.markdown("---")
            st.markdown("### ⚖️ 裁判总结")
            st.markdown(record["judge"])

# ============================================================================
# 页脚
# ============================================================================
st.markdown('<div class="footer">Powered by Streamlit + LangChain + DeepSeek Chat</div>', unsafe_allow_html=True)
