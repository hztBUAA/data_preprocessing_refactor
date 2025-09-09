#!/usr/bin/env python
# -*- coding: utf-8 -*-

from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

def test_prostate_classification():
    # 测试文本（从实际数据中提取）
    test_text = """双肾形态、大小正常，内部结构清晰，双肾盂及输尿管无扩张。右肾内可见一个无回声，内可见分隔，大小约1.8x1.6cm，边界清，后方回声增强，CDI:未见明显血流信号。
经腹部扫查：前列腺外形轮廓清晰，内腺增大，大小约4.9x3.9cm，腺体内可见斑块样强回声。"""

    # 类别描述
    category_descriptions = {
        "增生": "前列腺体积增大，前列腺增生，前列腺腺体肥大",
        "未见明显增生": "前列腺未见明显增生，前列腺大小正常"
    }

    # 初始化模型
    print("正在加载 Qwen-7B 模型...")
    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen-7B", trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen-7B", device_map="auto", trust_remote_code=True)
    model.eval()
    print("模型加载完成")

    # 构建 prompt 模板
    prompt_template = """请分析以下医疗报告文本，判断其是否属于给定的类别。

医疗报告：
{text}

类别描述：
{category}: {description}

请仔细分析报告内容是否符合该类别的描述，并给出判断结果。只需回答"是"或"否"，并给出简短理由。

判断结果："""

    # 测试每个类别
    results = {}
    for category, description in category_descriptions.items():
        print(f"\n正在测试类别: {category}")
        
        # 构建完整的 prompt
        prompt = prompt_template.format(
            text=test_text,
            category=category,
            description=description
        )
        print("\nPrompt内容:")
        print(prompt)
        
        # 生成回答
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=50,  # 增加一些token以包含理由
                temperature=0.1,
                top_p=0.7,
                repetition_penalty=1.1
            )
        response = tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True).strip()
        
        print(f"\n模型回答: {response}")
        results[category] = response

    # 分析结果
    print("\n\n最终分析结果:")
    for category, response in results.items():
        confidence = 1.0 if "是" in response else 0.0
        print(f"{category}: {'是' if confidence > 0.5 else '否'} (置信度: {confidence})")
        print(f"完整回答: {response}\n")

if __name__ == "__main__":
    test_prostate_classification()
