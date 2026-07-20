import streamlit as st
import requests
import time


# 1. 使用 st.cache_data 实现自动缓存和定时刷新 (ttl=60 表示 60 秒后自动重新请求)
@st.cache_data(ttl=60)
def fetch_bitcoin_data():
    """
    纯业务逻辑：从 CoinGecko API 获取比特币数据。
    返回包含 success 状态的字典，不直接操作 UI。
    """
    url = "https://api.coingecko.com/api/v3/coins/bitcoin"
    params = {
        "localization": "false", "tickers": "false", "market_data": "true",
        "community_data": "false", "developer_data": "false", "sparkline": "false"
    }
    # 2. 添加 User-Agent 提高兼容性
    headers = {"User-Agent": "BitcoinPriceTracker/1.0 (Streamlit App)"}

    try:
        response = requests.get(url, params=params, headers=headers, timeout=10)

        if response.status_code == 429:
            return {"success": False, "error": "⚠️ API 请求过于频繁，已触发限流。请稍后再试。"}

        response.raise_for_status()
        data = response.json()

        market_data = data.get("market_data", {})
        return {
            "success": True,
            "data": {
                "price": market_data.get("current_price", {}).get("usd", 0),
                "change_24h": market_data.get("price_change_24h", 0),
                "change_pct_24h": market_data.get("price_change_percentage_24h", 0),
                "last_updated": market_data.get("last_updated", "N/A")
            }
        }
    except requests.exceptions.Timeout:
        return {"success": False, "error": "⏳ 请求超时，请检查网络连接。"}
    except requests.exceptions.RequestException as e:
        return {"success": False, "error": f"🌐 网络请求异常：{e}"}
    except ValueError:
        return {"success": False, "error": "❌ 解析API返回数据失败。"}
    except Exception as e:
        return {"success": False, "error": f"❌ 发生未知错误：{e}"}


def main():
    st.set_page_config(page_title="Bitcoin Price Tracker", page_icon="₿", layout="centered")
    st.title("₿ Bitcoin Price Tracker")
    st.markdown("实时追踪比特币（BTC）对美元（USD）的价格及24小时变化趋势。")

    # 顶部控制栏
    col1, col2 = st.columns([1, 3])
    with col1:
        # 清除缓存以强制手动刷新
        if st.button("🔄 手动刷新", use_container_width=True, type="primary"):
            fetch_bitcoin_data.clear()
            st.rerun()

    with col2:
        st.info(f"⏱️ 数据自动刷新间隔：60秒 | 上次获取：{time.strftime('%H:%M:%S')}")

    # 3. 业务与 UI 解耦：获取数据并在 UI 层处理错误
    with st.spinner("正在获取最新数据..."):
        result = fetch_bitcoin_data()

    if not result["success"]:
        st.error(result["error"])
        st.warning("⚠️ 数据获取失败，请检查网络或稍后重试。")
        return

    # 4. 优化 st.metric 展示逻辑，直接使用带符号的真实数值
    data = result["data"]
    price = data["price"]
    change_24h = data["change_24h"]
    change_pct_24h = data["change_pct_24h"]

    st.markdown("---")
    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(label="💰 当前价格 (USD)", value=f"${price:,.2f}", delta=f"{change_pct_24h:+.2f}%")

    with col2:
        # 直接显示带符号的金额，去掉 abs()
        st.metric(label="📈 24h 涨跌额 (USD)", value=f"${change_24h:,.2f}")

    with col3:
        # 直接显示带符号的百分比
        st.metric(label="📊 24h 涨跌幅", value=f"{change_pct_24h:+.2f}%")

    st.markdown("---")
    st.caption(f"📡 数据来源：CoinGecko API | 🕒 市场数据更新时间：{data['last_updated']}")


if __name__ == "__main__":
    main()