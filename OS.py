import os
import subprocess
import csv
import datetime

def run_psql_query(sql):
    cmd = ['perl', '/store/SRE/tools/psql.pl', '-d', 'dbac', '-q', sql]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    out, err = proc.communicate()
    lines = out.splitlines()
    return [line for line in lines if line.strip() and line.startswith("0")]

def write_to_file(lines, filepath):
    with open(filepath, 'w') as f:
        for line in lines:
            f.write(line + '\n')

def read_file(filepath):
    with open(filepath, 'r') as f:
        return [line.strip() for line in f if line.strip()]

def parse_and_merge_reports(error_lines, audit_lines):
    merged = []
    for line in error_lines:
        fields = line.split(',')
        merged.append((fields[0], fields[2][:19] + "|" + line))
    for line in audit_lines:
        fields = line.split(',')
        merged.append((fields[0], fields[5][:19] + "|" + line))
    merged.sort(key=lambda x: int(x[0]))
    return [entry[1] for entry in merged]

def deduplicate_errored_lines(lines):
    output = []
    prev_line = ''
    for line in lines:
        fields = line.split(',')
        if len(fields) == 3 and prev_line:
            prev_fields = prev_line.split(',')
            merged_line = ','.join([
                prev_fields[0], prev_fields[1], prev_fields[2], prev_fields[3],
                fields[1], prev_fields[5], fields[2]
            ] + prev_fields[7:14] + ["MERGEDERRORLINE"])
            output.append(merged_line)
        else:
            output.append(line)
        if len(fields) == 14:
            prev_line = line
    return output

def unique_by_keys(lines, key_indices):
    seen = set()
    result = []
    for line in reversed(lines):
        fields = line.split(',')
        key = ''.join([fields[i] for i in key_indices])
        if key not in seen:
            seen.add(key)
            result.append(line)
    return list(reversed(result))

def fill_none_end_times(lines):
    filled = []
    prev_start_time = ''
    for line in reversed(lines):
        fields = line.split(',')
        if len(fields) > 6 and fields[4] == "eNone" and fields[6] == "":
            fields[6] = prev_start_time
        else:
            prev_start_time = fields[5]
        filled.append(','.join(fields))
    return list(reversed(filled))

def parse_datetime(dt_str):
    try:
        return datetime.datetime.strptime(dt_str, '%Y-%m-%dT%H:%M:%S.%f')
    except:
        try:
            return datetime.datetime.strptime(dt_str, '%Y-%m-%dT%H:%M:%S')
        except:
            return None

def calculate_time_taken_and_write_output(lines, output_file):
    header = "Audit_Id,Audit_Name,Domain,Step,State,Start_Time:dt,End_Time,Raw_Hits:n,Unique_Hits:n,Verify_Hits:n,DataConversion_Count:n,Size_KBytes:n,ConvertedSize_KBytes:n,UserName,TimeTaken:n"
    with open(output_file, 'w') as f:
        f.write(header + '\n')
        for line in lines:
            fields = line.split(',')
            start = parse_datetime(fields[5]) if len(fields) > 6 else None
            end = parse_datetime(fields[6]) if len(fields) > 6 else None
            if start and end:
                diff_ms = int((end - start).total_seconds() * 1000)
            else:
                diff_ms = 0
            f.write('%s,%d\n' % (','.join(fields), diff_ms))

def main():
    running_dir = os.path.dirname(os.path.abspath(__file__))
    csv_file = os.path.join(running_dir, "Audit_Step_Level.csv")

    # Step 1: Audit Report Query
    audit_sql = """SELECT ... FROM ... WHERE ..."""  # Replace with your actual SQL
    audit_lines = run_psql_query(audit_sql)
    audit_report_path = os.path.join(running_dir, "AuditReport.txt")
    write_to_file(audit_lines, audit_report_path)

    # Step 2: Error Report Query
    error_sql = """SELECT ... FROM ... WHERE ..."""  # Replace with your actual SQL
    error_lines = run_psql_query(error_sql)
    error_report_path = os.path.join(running_dir, "Audit_Error_Report.txt")
    write_to_file(error_lines, error_report_path)

    # Step 3: Merge Reports
    merged_lines = parse_and_merge_reports(error_lines, audit_lines)
    merged_path = os.path.join(running_dir, "AuditReport_Merged.txt")
    write_to_file(merged_lines, merged_path)

    # Step 4: Deduplicate errored records
    deduped_lines = deduplicate_errored_lines(merged_lines)
    deduped_path = os.path.join(running_dir, "AuditReport_Merged_Errored.txt")
    write_to_file(deduped_lines, deduped_path)

    # Step 5: Remove duplicates by Step+StartTime (fields[3] and fields[5])
    uniq_lines = unique_by_keys(deduped_lines, [3, 5])
    audit_step_csv = os.path.join(running_dir, "Audit_Step.csv")
    write_to_file(uniq_lines, audit_step_csv)

    # Step 6: Fill missing end times
    filled_lines = fill_none_end_times(uniq_lines)
    audit_step_csv_new = os.path.join(running_dir, "Audit_Step.csv.new")
    write_to_file(filled_lines, audit_step_csv_new)

    # Step 7: Final output with TimeTaken
    calculate_time_taken_and_write_output(filled_lines, csv_file)

    # Step 8: Cleanup
    for fpath in [merged_path, deduped_path, audit_step_csv, audit_step_csv_new]:
        if os.path.exists(fpath):
            os.remove(fpath)

    # Step 9: Ingest into Elasticsearch
    subprocess.call([
        "python", "/store/SRE/tools/elasticsearch_framework.py",
        "-i", csv_file,
        "--sli=Audit-Step-Level",
        "--indexkey={Audit_Id}_{Step}_{State}_{date}",
        "--ei"
    ])

if __name__ == "__main__":
    main()
