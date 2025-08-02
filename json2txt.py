import json


def extract_user_text(json_file, output_file):
    try:
        # 读取JSON文件
        with open(json_file, 'r', encoding='utf-8') as f:
            data = json.load(f)

        # 打开输出文件
        with open(output_file, 'w', encoding='utf-8') as f:
            # 遍历JSON数据，提取每个user字段
            for item in data:
                if 'user' in item:
                    f.write(item['user'] + '\n')
                else:
                    print(f"警告: 跳过无效条目: {item}")

        print(f"成功将user内容保存到 {output_file}")

    except FileNotFoundError:
        print(f"错误: 文件 {json_file} 不存在")
    except json.JSONDecodeError:
        print(f"错误: {json_file} 不是有效的JSON文件")
    except Exception as e:
        print(f"发生错误: {str(e)}")


# 使用示例
if __name__ == "__main__":
    input_json = "original_data/10test.json"  # 输入JSON文件名
    output_txt = "questions/10test.txt"  # 输出TXT文件名
    extract_user_text(input_json, output_txt)