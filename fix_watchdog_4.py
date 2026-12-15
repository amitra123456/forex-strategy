with open('trading/master_watchdog.py', 'r', encoding='utf-8') as f:
    lines = f.readlines()

new_lines = []
for line in lines:
    if line.startswith('        creationflags'):
        new_lines.append(line.replace('        creationflags', '    creationflags'))
    elif line.startswith('        process = subprocess'):
        new_lines.append(line.replace('        process = subprocess', '    process = subprocess'))
    elif line.startswith('            ['):
        new_lines.append(line.replace('            [', '        ['))
    elif line.startswith('            stdout'):
        new_lines.append(line.replace('            stdout', '        stdout'))
    elif line.startswith('            stderr'):
        new_lines.append(line.replace('            stderr', '        stderr'))
    elif line.startswith('            cwd'):
        new_lines.append(line.replace('            cwd', '        cwd'))
    elif line.startswith('            env'):
        new_lines.append(line.replace('            env', '        env'))
    elif line.startswith('        )'):
        new_lines.append(line.replace('        )', '    )'))
    else:
        new_lines.append(line)

with open('trading/master_watchdog.py', 'w', encoding='utf-8') as f:
    f.writelines(new_lines)
print('Fixed!')
