#!/usr/bin/env python3
"""
测试OpenAI API连接的简单脚本
"""

import os
from openai import OpenAI

def test_openai_connection():
    """测试OpenAI API连接"""
    print("🔍 测试OpenAI API连接...")
    print("=" * 50)
    
    # 获取API Key
    api_key = os.getenv("OPENAI_API_KEY")
    print(f"📋 API Key状态: {'✅ 已设置' if api_key else '❌ 未设置'}")
    
    if not api_key:
        print("❌ 错误: OPENAI_API_KEY环境变量未设置!")
        print("👉 请先设置环境变量: export OPENAI_API_KEY='your-api-key'")
        return False
    
    # 显示API Key前缀（不显示完整key）
    print(f"🔑 API Key前缀: {api_key[:10]}...")
    
    try:
        # 创建OpenAI客户端
        client = OpenAI(api_key=api_key)
        
        # 测试简单对话
        print("\n💬 测试GPT-3.5-turbo对话...")
        response = client.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=[{
                "role": "user", 
                "content": "Hello, this is a test. Please reply with 'OK' only."
            }],
            max_tokens=10,
            temperature=0
        )
        
        reply = response.choices[0].message.content.strip()
        print(f"✅ GPT-3.5-turbo连接成功! 回复: {reply}")
        
        # 测试embedding
        print("\n🎯 测试text-embedding-3-small...")
        embedding_response = client.embeddings.create(
            model="text-embedding-3-small",
            input=["This is a test sentence for embedding."]
        )
        
        embedding_dim = len(embedding_response.data[0].embedding)
        print(f"✅ Embedding API连接成功! 维度: {embedding_dim}")
        
        return True
        
    except Exception as e:
        print(f"❌ OpenAI API连接失败!")
        print(f"错误类型: {type(e).__name__}")
        print(f"错误信息: {str(e)}")
        
        # 常见错误提示
        if "timeout" in str(e).lower():
            print("\n💡 超时错误提示:")
            print("- 检查网络连接是否稳定")
            print("- 尝试使用代理或VPN")
            print("- 检查防火墙设置")
        elif "authentication" in str(e).lower() or "api key" in str(e).lower():
            print("\n💡 认证错误提示:")
            print("- 检查API Key是否正确")
            print("- 确认API Key是否有效")
            print("- 检查账户是否有足够额度")
        elif "rate limit" in str(e).lower():
            print("\n💡 速率限制提示:")
            print("- 等待一段时间后重试")
            print("- 降低请求频率")
        
        return False

if __name__ == "__main__":
    success = test_openai_connection()
    print(f"\n{'='*50}")
    if success:
        print("🎉 OpenAI API连接测试通过!")
    else:
        print("🔧 请先解决连接问题再运行ingest.py")