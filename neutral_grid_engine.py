"""
==============================================
OKX中性网格交易引擎 (Neutral Grid Trading Engine)
==============================================
基于 python-okx 库直接调用官方API
核心: 交易引擎 + 杠杆借贷 + 中性仓位管理

算法原理:
1. 买入部分 = 自有资金（现货）
2. 卖出部分 = 借币卖空（杠杆融币）
3. 目标: 买入金额 = 卖出金额（仓位绝对中性）
4. 收益: 价格波动时的低买高卖利差

杠杆机制:
- 现货杠杆模式: 需要开启账户的"币币杠杆"账户类型
- 借入资金自动配对，系统管理借贷利息
- 保证金比例: (可用本金) / (已借资金) >= 保证金要求
"""

import ccxt.okx as okx_exchange
from okx.api import API as OKX_API
import time
import logging
from dataclasses import dataclass
from typing import List, Dict, Tuple, Optional
from decimal import Decimal
import json

# ======================= 配置参数 =======================

class Config:
    """全局配置参数"""
    
    # 1. API 凭证
    API_KEY = "your_api_key"
    SECRET_KEY = "your_secret_key"
    PASSPHRASE = "your_passphrase"
    SANDBOX = True  # True=测试网, False=主网
    
    # 2. 交易标的
    INSTRUMENT_ID = "BTC-USDT"          # 交易对
    SETTLEMENT_CURRENCY = "USDT"        # 结算币种
    UNDERLYING_ASSET = "BTC"            # 标的资产
    MARGIN_MODE = "cross"               # 全仓/逐仓: cross/isolated
    LEVERAGE = 2.0                      # 杠杆倍数
    
    # 3. 网格参数
    PRICE_MIN = 40000                   # 网格下限价格
    PRICE_MAX = 50000                   # 网格上限价格
    GRID_COUNT = 20                     # 网格数量
    PRICE_PRECISION = 2                 # 价格精度
    QTY_PRECISION = 4                   # 数量精度
    
    # 4. 杠杆网格专用参数
    TOTAL_INVESTMENT_USDT = 10000       # 总投入USDT
    # 计算逻辑:
    # - 买入部分 = TOTAL_INVESTMENT_USDT * 0.5 (现货多头)
    # - 卖出部分 = TOTAL_INVESTMENT_USDT * 0.5 (借币空头)
    # - 杠杆资金来源: 卖出部分通过杠杆借币获得
    
    MARGIN_RATIO_MIN = 1.5              # 最小保证金比例(风控)
    MARGIN_RATIO_WARN = 2.0             # 保证金预警比例
    
    # 5. 风控参数
    MAX_POSITION_IMBALANCE = 0.05       # 仓位不均衡告警(5%)
    PRICE_BREAKOUT_THRESHOLD = 0.10     # 价格突破网格范围(10%)
    ORDER_TIMEOUT_SEC = 600             # 订单超时(秒)
    RETRY_TIMES = 3                     # API重试次数
    RETRY_DELAY = 1                     # 重试延迟(秒)
    
    # 6. 监控参数
    TICK_INTERVAL = 5                   # 主循环轮询间隔(秒)
    LOG_LEVEL = logging.INFO

# ======================= 日志配置 =======================

logging.basicConfig(
    level=Config.LOG_LEVEL,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# ======================= 数据结构 =======================

@dataclass
class GridLevel:
    """网格层级"""
    level_id: int                       # 层级ID
    price: Decimal                      # 网格价格
    side: str                           # 'buy' 或 'sell'
    order_id: Optional[str] = None      # OKX订单ID
    status: str = 'pending'             # pending/active/filled/cancelled
    filled_qty: Decimal = Decimal('0')  # 成交数量

@dataclass
class Position:
    """仓位信息"""
    long_qty: Decimal                   # 多头仓位(BTC)
    short_qty: Decimal                  # 空头仓位(借币卖出)
    long_value_usdt: Decimal            # 多头价值(USDT)
    short_value_usdt: Decimal           # 空头价值(USDT)
    borrowed_usdt: Decimal              # 已借入USDT
    available_margin: Decimal           # 可用保证金
    margin_ratio: Decimal               # 保证金比例
    
    @property
    def net_position(self) -> Decimal:
        """净仓位 = 多头 - 空头(应该为0表示中性)"""
        return self.long_qty - self.short_qty
    
    @property
    def position_imbalance(self) -> Decimal:
        """仓位不均衡度 = |多头价值 - 空头价值| / 总价值"""
        total = self.long_value_usdt + self.short_value_usdt
        if total == 0:
            return Decimal('0')
        return abs(self.long_value_usdt - self.short_value_usdt) / total

# ======================= 交易引擎核心 =======================

class NeutralGridEngine:
    """
    中性网格交易引擎核心类
    
    关键模块:
    1. 网格计算 - 生成等距网格
    2. 下单逻辑 - 多空对称挂单
    3. 仓位管理 - 跟踪借贷和持仓
    4. 补单逻辑 - 成交后自动补单
    5. 风险监控 - 保证金/突破检查
    """
    
    def __init__(self, config: Config):
        self.config = config
        self.api = self._init_okx_api()
        self.grid_levels: List[GridLevel] = []
        self.current_position: Optional[Position] = None
        self.last_price = Decimal('0')
        self.is_running = False
        
        logger.info(f"交易引擎初始化: {config.INSTRUMENT_ID} | 杠杆: {config.LEVERAGE}x | 投入: {config.TOTAL_INVESTMENT_USDT} USDT")
    
    def _init_okx_api(self):
        """初始化OKX API客户端"""
        api = OKX_API(
            api_key=self.config.API_KEY,
            api_secret=self.config.SECRET_KEY,
            passphrase=self.config.PASSPHRASE,
            flag="1" if self.config.SANDBOX else "0",  # 0=主网, 1=测试网
        )
        return api
    
    # ==================== 网格计算模块 ====================
    
    def calculate_grid_levels(self, current_price: Decimal) -> List[GridLevel]:
        """
        计算网格层级
        
        算法:
        1. 等距分割价格区间
        2. 下半部分(低于中点) = 买单(多头)
        3. 上半部分(高于中点) = 卖单(空头)
        4. 确保多空对称
        
        Args:
            current_price: 当前市场价格
            
        Returns:
            网格层级列表
        """
        grid_levels = []
        price_min = Decimal(str(self.config.PRICE_MIN))
        price_max = Decimal(str(self.config.PRICE_MAX))
        grid_count = self.config.GRID_COUNT
        
        # 等距价格差
        price_step = (price_max - price_min) / grid_count
        
        mid_price = (price_min + price_max) / 2
        
        # 生成网格
        for i in range(grid_count + 1):
            price = price_min + price_step * i
            
            if price < mid_price:
                # 下半部分 = 买单(多头)
                side = 'buy'
                level_id = i
            elif price > mid_price:
                # 上半部分 = 卖单(空头)
                side = 'sell'
                level_id = grid_count - i
            else:
                # 中点不挂单(参考点)
                continue
            
            grid_level = GridLevel(
                level_id=level_id,
                price=price.quantize(Decimal(10) ** -self.config.PRICE_PRECISION),
                side=side,
                status='pending'
            )
            grid_levels.append(grid_level)
        
        logger.info(f"网格计算完成: {len(grid_levels)} 格 | 范围: {price_min}-{price_max} | 买单: {len([g for g in grid_levels if g.side == 'buy'])} | 卖单: {len([g for g in grid_levels if g.side == 'sell'])}")
        
        return grid_levels
    
    # ==================== 订单计算模块 ====================
    
    def calculate_order_quantity(self) -> Decimal:
        """
        计算每格订单数量
        
        中性网格逻辑:
        1. 总资金 = TOTAL_INVESTMENT_USDT
        2. 买入部分 = 总资金 * 0.5 / 网格买单数量
        3. 卖出部分 = 总资金 * 0.5 / 网格卖单数量(通过借币执行)
        4. 买入金额 = 卖出金额 => 多空对称
        
        Returns:
            每格BTC数量
        """
        # 计算应该买入和卖出的总金额
        buy_budget_usdt = Decimal(str(self.config.TOTAL_INVESTMENT_USDT)) / 2  # 50% 用于买入
        sell_budget_usdt = Decimal(str(self.config.TOTAL_INVESTMENT_USDT)) / 2  # 50% 用于卖出(借币)
        
        # 网格买卖单数量
        buy_levels = len([g for g in self.grid_levels if g.side == 'buy'])
        sell_levels = len([g for g in self.grid_levels if g.side == 'sell'])
        
        if buy_levels == 0 or sell_levels == 0:
            logger.warning("网格配置错误: 没有买单或卖单")
            return Decimal('0')
        
        # 每格平均价格(用于计算数量)
        avg_buy_price = (Decimal(str(self.config.PRICE_MIN)) + Decimal(str(self.config.PRICE_MAX))) / 2
        
        # 每格BTC数量 = 总资金 / (网格数 * 平均价格)
        qty_per_grid = buy_budget_usdt / (buy_levels * avg_buy_price)
        
        return qty_per_grid.quantize(Decimal(10) ** -self.config.QTY_PRECISION)
    
    # ==================== 杠杆借贷模块 ====================
    
    def enable_margin_trading(self) -> bool:
        """
        启用现货杠杆交易
        
        步骤:
        1. 设置账户为杠杆账户(币币杠杆)
        2. 启用指定交易对的杠杆
        3. 设置杠杆倍数
        4. 设置借贷模式(自动借贷)
        
        Returns:
            成功标志
        """
        try:
            # 1. 设置交易账户杠杆
            resp = self.api.post(
                "/api/v5/account/set-leverage",
                {
                    "lever": str(int(self.config.LEVERAGE)),
                    "mgnMode": self.config.MARGIN_MODE,  # cross/isolated
                    "instId": self.config.INSTRUMENT_ID,
                }
            )
            
            if resp.get('code') == '0':
                logger.info(f"杠杆设置成功: {self.config.LEVERAGE}x | 模式: {self.config.MARGIN_MODE}")
                return True
            else:
                logger.error(f"杠杆设置失败: {resp}")
                return False
                
        except Exception as e:
            logger.error(f"启用杠杆交易异常: {e}")
            return False
    
    def get_borrowed_info(self) -> Dict:
        """
        获取借贷信息
        
        Returns:
            借贷详情 {已借USDT, 未还USDT, 借贷利息等}
        """
        try:
            resp = self.api.get(
                "/api/v5/account/borrow-repay-record",
                {
                    "ccy": self.config.SETTLEMENT_CURRENCY,
                }
            )
            
            if resp.get('code') == '0':
                return resp.get('data', [{}])[0]
            else:
                logger.warning(f"获取借贷信息失败: {resp}")
                return {}
                
        except Exception as e:
            logger.error(f"获取借贷信息异常: {e}")
            return {}
    
    def auto_borrow_funds(self, amount_usdt: Decimal) -> bool:
        """
        自动借入资金
        
        中性网格的卖出部分需要通过借币实现:
        1. 借入USDT(通过融币功能)
        2. 用借入的USDT卖出BTC
        3. 持有BTC多头 + 空头债务(需归还)
        
        Args:
            amount_usdt: 要借入的USDT金额
            
        Returns:
            成功标志
        """
        try:
            resp = self.api.post(
                "/api/v5/account/borrow-repay",
                {
                    "ccy": self.config.SETTLEMENT_CURRENCY,
                    "side": "borrow",  # 借入
                    "amt": str(amount_usdt),
                }
            )
            
            if resp.get('code') == '0':
                logger.info(f"成功借入 {amount_usdt} USDT")
                return True
            else:
                logger.warning(f"借入失败: {resp}")
                return False
                
        except Exception as e:
            logger.error(f"借入资金异常: {e}")
            return False
    
    # ==================== 下单模块 ====================
    
    def place_grid_orders(self) -> int:
        """
        批量下单: 在所有网格层级挂单
        
        逻辑:
        1. 遍历网格层级
        2. 根据side(买/卖)构建订单
        3. 异步批量提交订单
        4. 返回成功下单数
        
        Returns:
            成功下单数
        """
        qty_per_grid = self.calculate_order_quantity()
        successful_orders = 0
        
        for grid in self.grid_levels:
            if grid.status != 'pending':
                continue
            
            try:
                order_id = self._place_single_order(
                    side=grid.side,
                    price=grid.price,
                    qty=qty_per_grid
                )
                
                if order_id:
                    grid.order_id = order_id
                    grid.status = 'active'
                    successful_orders += 1
                    logger.info(f"下单成功 | {grid.side.upper()} {qty_per_grid} @ {grid.price} USDT | 订单ID: {order_id}")
                    
            except Exception as e:
                logger.error(f"下单异常: {e}")
        
        logger.info(f"批量下单结果: {successful_orders}/{len(self.grid_levels)} 成功")
        return successful_orders
    
    def _place_single_order(self, side: str, price: Decimal, qty: Decimal) -> Optional[str]:
        """
        下单单笔订单
        
        Args:
            side: 'buy' or 'sell'
            price: 限价
            qty: 数量
            
        Returns:
            订单ID 或 None
        """
        order_type = "buy" if side == "buy" else "sell"
        
        try:
            resp = self.api.post(
                "/api/v5/trade/order",
                {
                    "instId": self.config.INSTRUMENT_ID,
                    "tdMode": "cross",  # 全仓杠杆
                    "side": order_type,
                    "ordType": "limit",
                    "px": str(price),
                    "sz": str(qty),
                }
            )
            
            if resp.get('code') == '0':
                order_id = resp['data'][0].get('ordId')
                return order_id
            else:
                logger.warning(f"下单失败: {resp}")
                return None
                
        except Exception as e:
            logger.error(f"下单异常: {e}")
            return None
    
    # ==================== 订单管理模块 ====================
    
    def check_filled_orders(self) -> List[GridLevel]:
        """
        检查已成交的订单，返回需要补单的网格
        
        逻辑:
        1. 查询所有待成交订单
        2. 检查是否有成交
        3. 更新网格状态
        4. 返回需要补单的网格层级
        
        Returns:
            已成交的网格列表
        """
        filled_grids = []
        
        for grid in self.grid_levels:
            if grid.order_id is None or grid.status == 'filled':
                continue
            
            try:
                # 查询订单状态
                resp = self.api.get(
                    "/api/v5/trade/order",
                    {
                        "instId": self.config.INSTRUMENT_ID,
                        "ordId": grid.order_id,
                    }
                )
                
                if resp.get('code') == '0':
                    order_info = resp['data'][0]
                    state = order_info.get('state')
                    filled = Decimal(order_info.get('accFillSz', '0'))
                    
                    if state == 'filled':
                        # 订单已成交
                        grid.status = 'filled'
                        grid.filled_qty = filled
                        filled_grids.append(grid)
                        logger.info(f"订单成交: {grid.side.upper()} {filled} @ {grid.price}")
                    
                    elif state == 'canceled':
                        grid.status = 'cancelled'
                        
            except Exception as e:
                logger.warning(f"查询订单异常: {e}")
        
        return filled_grids
    
    def replenish_orders(self, filled_grids: List[GridLevel]):
        """
        补单逻辑: 成交后自动在对侧挂单
        
        例如:
        - 买入网格成交 => 在卖出侧补单(稍高价格)
        - 卖出网格成交 => 在买入侧补单(稍低价格)
        
        Args:
            filled_grids: 已成交的网格
        """
        for grid in filled_grids:
            try:
                # 补单价格: 相邻网格的价格
                if grid.side == 'buy':
                    # 买单成交 => 补卖单
                    replenish_price = grid.price + Decimal(str(self.config.PRICE_MIN / self.config.GRID_COUNT))
                    replenish_side = 'sell'
                else:
                    # 卖单成交 => 补买单
                    replenish_price = grid.price - Decimal(str(self.config.PRICE_MIN / self.config.GRID_COUNT))
                    replenish_side = 'buy'
                
                # 下补单
                order_id = self._place_single_order(
                    side=replenish_side,
                    price=replenish_price,
                    qty=grid.filled_qty
                )
                
                if order_id:
                    logger.info(f"补单成功 | {replenish_side.upper()} {grid.filled_qty} @ {replenish_price}")
                    
            except Exception as e:
                logger.error(f"补单失败: {e}")
    
    # ==================== 仓位计算模块 ====================
    
    def fetch_position(self) -> Optional[Position]:
        """
        实时获取仓位信息
        
        ���用API获取:
        1. 账户余额(USDT, BTC)
        2. 已借USDT金额
        3. 计算仓位中性度
        4. 检查保证金比例
        
        Returns:
            Position对象 或 None
        """
        try:
            # 获取账户余额
            balance_resp = self.api.get("/api/v5/account/balance")
            if balance_resp.get('code') != '0':
                logger.warning(f"获取余额失败: {balance_resp}")
                return None
            
            balance_data = balance_resp['data'][0]
            details = balance_data.get('details', [])
            
            # 提取BTC和USDT余额
            btc_balance = Decimal('0')
            usdt_balance = Decimal('0')
            borrowed_usdt = Decimal('0')
            
            for detail in details:
                ccy = detail.get('ccy')
                if ccy == self.config.UNDERLYING_ASSET:
                    btc_balance = Decimal(detail.get('cashBal', '0'))
                elif ccy == self.config.SETTLEMENT_CURRENCY:
                    usdt_balance = Decimal(detail.get('cashBal', '0'))
                    borrowed_usdt = Decimal(detail.get('disb', '0'))  # 已借入
            
            # 计算仓位价值
            long_value = btc_balance * self.last_price
            short_value = borrowed_usdt  # 空头债务(需用USDT还)
            
            # 计算保证金比例
            margin_ratio = (usdt_balance + long_value) / (short_value + Decimal('0.01')) if short_value > 0 else Decimal('999')
            
            position = Position(
                long_qty=btc_balance,
                short_qty=borrowed_usdt / self.last_price if self.last_price > 0 else Decimal('0'),
                long_value_usdt=long_value,
                short_value_usdt=short_value,
                borrowed_usdt=borrowed_usdt,
                available_margin=usdt_balance,
                margin_ratio=margin_ratio
            )
            
            self.current_position = position
            return position
            
        except Exception as e:
            logger.error(f"获取仓位异常: {e}")
            return None
    
    # ==================== 风险控制模块 ====================
    
    def check_risk(self) -> bool:
        """
        风控检查 - 多层保护
        
        检查项:
        1. 保证金比例 (防爆仓)
        2. 仓位不均衡 (防单边敞口)
        3. 价格突破 (防止超出网格)
        4. 借贷利息成本
        
        Returns:
            风险状态 (True=安全, False=告警/风险)
        """
        if not self.current_position:
            return True
        
        pos = self.current_position
        
        # 1. 保证金检查
        if pos.margin_ratio < self.config.MARGIN_RATIO_MIN:
            logger.error(f"爆仓风险! 保证金比例: {pos.margin_ratio:.2f} < {self.config.MARGIN_RATIO_MIN}")
            return False
        
        if pos.margin_ratio < self.config.MARGIN_RATIO_WARN:
            logger.warning(f"保证金预警! 比例: {pos.margin_ratio:.2f}")
        
        # 2. 仓位不均衡检查
        imbalance = pos.position_imbalance
        if imbalance > Decimal(str(self.config.MAX_POSITION_IMBALANCE)):
            logger.warning(f"仓位不均衡: {imbalance:.2%} | 多: {pos.long_value_usdt} | 空: {pos.short_value_usdt}")
        
        # 3. 价格突破检查
        price_range = Decimal(str(self.config.PRICE_MAX)) - Decimal(str(self.config.PRICE_MIN))
        min_price = Decimal(str(self.config.PRICE_MIN)) - price_range * Decimal(str(self.config.PRICE_BREAKOUT_THRESHOLD))
        max_price = Decimal(str(self.config.PRICE_MAX)) + price_range * Decimal(str(self.config.PRICE_BREAKOUT_THRESHOLD))
        
        if self.last_price < min_price or self.last_price > max_price:
            logger.error(f"价格突破网格范围! 当前: {self.last_price} | 安全范围: {min_price}-{max_price}")
            return False
        
        return True
    
    # ==================== 主循环模块 ====================
    
    def run(self):
        """
        交易引擎主循环
        
        步骤:
        1. 启用杠杆交易
        2. 计算网格
        3. 初始下单
        4. 主循环: 轮询行情 -> 检查成交 -> 补单 -> 风控检查
        """
        self.is_running = True
        
        # 步骤1: 启用杠杆
        if not self.enable_margin_trading():
            logger.error("启用杠杆失败,退出")
            return
        
        # 步骤2: 计算网格并初始化
        self.grid_levels = self.calculate_grid_levels(Decimal(str(self.config.PRICE_MIN)))
        qty = self.calculate_order_quantity()
        logger.info(f"每格下单量: {qty} {self.config.UNDERLYING_ASSET}")
        
        # 步骤3: 初始下单
        self.place_grid_orders()
        
        # 步骤4: 主循环
        logger.info("进入主循环...")
        loop_count = 0
        
        while self.is_running:
            try:
                loop_count += 1
                
                # 获取当前价格
                ticker_resp = self.api.get(
                    "/api/v5/market/ticker",
                    {"instId": self.config.INSTRUMENT_ID}
                )
                
                if ticker_resp.get('code') == '0':
                    self.last_price = Decimal(ticker_resp['data'][0]['last'])
                    logger.debug(f"[{loop_count}] 当前价格: {self.last_price}")
                
                # 获取实时仓位
                self.fetch_position()
                
                # 检查已成交订单
                filled_grids = self.check_filled_orders()
                
                # 补单
                if filled_grids:
                    self.replenish_orders(filled_grids)
                
                # 风控检查
                if not self.check_risk():
                    logger.error("风控触发,暂停交易")
                    break
                
                # 打印仓位信息
                if self.current_position:
                    pos = self.current_position
                    logger.info(f"仓位 | 多头: {pos.long_qty} | 空头: {pos.short_qty} | 净仓: {pos.net_position} | 保证金: {pos.margin_ratio:.2f}x | 借贷: {pos.borrowed_usdt} USDT")
                
                # 轮询间隔
                time.sleep(self.config.TICK_INTERVAL)
                
            except KeyboardInterrupt:
                logger.info("用户中断,退出")
                break
            except Exception as e:
                logger.error(f"主循环异常: {e}")
                time.sleep(self.config.RETRY_DELAY)
    
    def stop(self):
        """停止交易引擎"""
        self.is_running = False
        logger.info("交易引擎停止")

# ======================= 启动脚本 =======================

if __name__ == "__main__":
    
    # 创建配置
    config = Config()
    
    # 创建交易引擎
    engine = NeutralGridEngine(config)
    
    try:
        # 启动引擎
        engine.run()
    except KeyboardInterrupt:
        engine.stop()
