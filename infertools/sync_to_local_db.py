import sqlite3
import pymysql
from influxdb import InfluxDBClient
import logging
import numpy as np
from tqdm import tqdm
import json

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# ==================== 远程数据库配置 ====================
MYSQL_CONFIG = {
    'host': '192.168.8.231',
    'port': 3306,
    'user': 'app_user',
    'password': 'Mysql@2023',
    'database': 'tighten_edge_cyefi'
}

INFLUXDB_CONFIG = {
    'host': '192.168.8.231',
    'port': 8086,
    'username': 'app_user',
    'password': 'Influxdb@2023',
    'database': 'icare_cyefi'
}

INFLUX_FIELDS = {
    'torque': 'C-FA-PTO-ST01-AT01-AB001',
    'angle': 'C-FA-PTO-ST01-AT01-AB002',
    'status': 'C-FA-PTO-ST01-AT01-AA005'
}

# 本地数据库文件
LOCAL_DB_FILE = "curves_dataset.db"

def init_local_db():
    """初始化本地SQLite数据库"""
    conn = sqlite3.connect(LOCAL_DB_FILE)
    c = conn.cursor()
    # 创建表：存储元数据和曲线数据（JSON格式）
    c.execute('''
        CREATE TABLE IF NOT EXISTS curves (
            curve_id TEXT PRIMARY KEY,
            start_time INTEGER,
            end_time INTEGER,
            status INTEGER, -- 1=Normal, 0=Abnormal
            torque_curve TEXT, -- JSON array
            angle_curve TEXT, -- JSON array
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    conn.commit()
    return conn

def get_curve_from_influx(client, start_time, end_time):
    """从InfluxDB获取曲线和状态"""
    try:
        # 1. 查询状态
        status_query = f"""
        SELECT * FROM history 
        WHERE item_code='{INFLUX_FIELDS['status']}' 
        AND time >= {start_time}000 
        AND time <= {end_time}000
        """
        status_points = list(client.query(status_query).get_points())
        
        status_val = 0 # 默认异常
        if status_points:
            for p in status_points:
                if p['value'] == 1:
                    status_val = 1
                    break
                    
        # 2. 查询扭矩
        torque_query = f"""
        SELECT * FROM history 
        WHERE item_code='{INFLUX_FIELDS['torque']}' 
        AND time >= {start_time}000 
        AND time <= {end_time}000
        ORDER BY time ASC
        """
        torque_points = list(client.query(torque_query).get_points())
        
        if not torque_points:
            return None, None, None
            
        torque_values = [p['value'] for p in torque_points]
        # 简单清洗None和NaN
        torque_values = [0.0 if v is None or np.isnan(v) else float(v) for v in torque_values]
        
        # 3. 查询角度
        angle_query = f"""
        SELECT * FROM history 
        WHERE item_code='{INFLUX_FIELDS['angle']}' 
        AND time >= {start_time}000 
        AND time <= {end_time}000
        ORDER BY time ASC
        """
        angle_points = list(client.query(angle_query).get_points())
        
        angle_values = []
        if angle_points:
            angle_values = [p['value'] for p in angle_points]
            # 简单清洗None和NaN
            angle_values = [0.0 if v is None or np.isnan(v) else float(v) for v in angle_values]
        
        return torque_values, angle_values, status_val
        
    except Exception as e:
        logger.error(f"Influx Error: {e}")
        return None, None, None

def sync_data(start_date, end_date):
    """
    同步数据：MySQL (元数据) + InfluxDB (曲线) -> Local SQLite
    """
    # 1. 连接本地DB
    local_conn = init_local_db()
    local_cursor = local_conn.cursor()
    
    # 2. 从MySQL获取元数据列表
    logger.info(f"正在从MySQL获取元数据 ({start_date} ~ {end_date})...")
    mysql_conn = pymysql.connect(**MYSQL_CONFIG)
    mysql_cursor = mysql_conn.cursor()
    
    import datetime
    start_dt = datetime.datetime.strptime(start_date + ' 00:00:00', '%Y-%m-%d %H:%M:%S')
    end_dt = datetime.datetime.strptime(end_date + ' 23:59:59', '%Y-%m-%d %H:%M:%S')
    start_ts = int(start_dt.timestamp() * 1000000)
    end_ts = int(end_dt.timestamp() * 1000000)
    
    query = """
        SELECT curve_id, start_time, end_time 
        FROM t_equip_cond_detail_tighten3
        WHERE start_time >= %s AND start_time <= %s
    """
    mysql_cursor.execute(query, (start_ts, end_ts))
    results = mysql_cursor.fetchall()
    
    logger.info(f"发现 {len(results)} 条记录，准备同步曲线...")
    mysql_cursor.close()
    mysql_conn.close()
    
    # 3. 遍历并从InfluxDB拉取曲线，存入本地
    influx_client = InfluxDBClient(**INFLUXDB_CONFIG)
    
    count = 0
    skipped = 0
    
    # 使用事务批量插入，提高速度
    try:
        local_conn.execute('BEGIN TRANSACTION')
        
        for curve_id, s_time, e_time in tqdm(results, desc="Syncing"):
            s_time = int(s_time)
            e_time = int(e_time)
            
            # 检查本地是否已存在，跳过（断点续传）
            local_cursor.execute("SELECT 1 FROM curves WHERE curve_id=?", (str(curve_id),))
            if local_cursor.fetchone():
                skipped += 1
                continue
                
            torque_vals, angle_vals, status_val = get_curve_from_influx(influx_client, s_time, e_time)
            
            if torque_vals and len(torque_vals) > 0:
                # 存入SQLite
                local_cursor.execute(
                    "INSERT INTO curves (curve_id, start_time, end_time, status, torque_curve, angle_curve) VALUES (?, ?, ?, ?, ?, ?)",
                    (str(curve_id), s_time, e_time, status_val, json.dumps(torque_vals), json.dumps(angle_vals))
                )
                count += 1
                
                # 每1000条提交一次，防内存炸
                if count % 1000 == 0:
                    local_conn.commit()
                    local_conn.execute('BEGIN TRANSACTION')
            else:
                # 记录一下无效的？这里选择忽略
                pass
                
        local_conn.commit()
    except Exception as e:
        local_conn.rollback()
        logger.error(f"Sync failed: {e}")
    finally:
        influx_client.close()
        local_conn.close()
        
    logger.info("同步完成！")
    logger.info(f"  - 新增: {count} 条")
    logger.info(f"  - 跳过: {skipped} 条")
    logger.info(f"  - 数据库文件: {LOCAL_DB_FILE}")

if __name__ == "__main__":
    # 配置要抓取的日期范围
    START_DATE = '2025-12-10'
    END_DATE = '2026-01-30'
    
    sync_data(START_DATE, END_DATE)
