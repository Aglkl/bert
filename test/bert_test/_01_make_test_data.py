import random
import os


def split_dataset(input_file, test_file, train_file, num_test_samples=50000):
    # 读取原始训练文件的所有行
    with open(input_file, 'r', encoding='utf-8') as f:
        lines = f.readlines()

    total_lines = len(lines)
    print(f"原始训练文件包含 {total_lines} 行数据")

    if num_test_samples >= total_lines:
        print(f"错误：测试样本数量 ({num_test_samples}) 不能大于等于总数据量 ({total_lines})")
        return

    # 随机选择要移除的行的索引
    indices_to_remove = random.sample(range(total_lines), num_test_samples)

    # 分离训练和测试数据
    test_lines = []
    remaining_lines = []

    for i, line in enumerate(lines):
        if i in indices_to_remove:
            test_lines.append(line)
        else:
            remaining_lines.append(line)

    # 写入测试文件
    with open(test_file, 'w', encoding='utf-8') as f:
        f.writelines(test_lines)

    # 更新训练文件（移除已用于测试的行）
    with open(train_file, 'w', encoding='utf-8') as f:
        f.writelines(remaining_lines)

    print(f"已生成测试文件 {test_file}，包含 {len(test_lines)} 行数据")
    print(f"已更新训练文件 {train_file}，剩余 {len(remaining_lines)} 行数据")


if __name__ == "__main__":
    input_file = r"D:\Anaconda3\news_classification\data\train.txt"
    test_file = r"D:\Anaconda3\news_classification\data\test.txt"
    train_file = r"D:\Anaconda3\news_classification\data\train_new.txt"

    # 设置随机种子以保证结果可重复（可选）
    random.seed(42)

    split_dataset(input_file, test_file, train_file, 50000)

    # 替换原始的train.txt文件
    os.replace(train_file, input_file)
    print("已完成数据集分割，原始train.txt已被更新")
