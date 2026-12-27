"""
Executor — Order management with broker reconciliation.

Live mode:
  - Market entry with a protective SL. Broker TP is left at 0 at entry so the
    broker does not close the full position at TP1 before scale-out runs.
  - Partial exits at TP1/TP2/TP3 (50%/30%/20%) are software-managed.
  - After TP1 the SL moves to entry, and the broker gets TP3 as a safety target.
  - Open positions are reconciled against MT5. Broker-side SL/TP closures are
    detected from position history and journaled with actual deal P&L including
    commission, swap, and fees.

DRY_RUN mode:
  - Mimics the same fill/exit rules with current bid/ask, symbol tick value, and
    PAPER_COMMISSION_PER_LOT. It does not touch the broker.
"""
import logging
import math
import threading
import time as _time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import List, Optional

try:
    import MetaTrader5 as mt5
except ImportError:  # Keep this module importable for tests/backtests on Linux.
    mt5 = None

from . import config

log = logging.getLogger(__name__)


@dataclass
class ManagedPosition:
    """State for a position being managed by the bot."""
    ticket: int
    direction: str           # "long" or "short"
    entry_price: float
    stop_loss: float
    take_profits: List[float]  # [TP1, TP2, TP3]
    total_volume: float
    remaining_volume: float
    risk_amount: float
    tp_stage: int = 0        # 0=none closed, 1=TP1 hit, 2=TP2 hit, 3=all closed
    breakeven_moved: bool = False
    opened_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    signal_type: str = ""
    key_level: float = 0.0
    confidence: float = 0.0
    initial_stop_loss: Optional[float] = None
    close_reason: str = ""
    # Used only by DRY_RUN so partial P&L is not lost when the trade closes.
    realized_pnl: float = 0.0
    realized_volume: float = 0.0
    exit_value: float = 0.0

    def __post_init__(self):
        if self.initial_stop_loss is None:
            self.initial_stop_loss = self.stop_loss


class Executor:
    """Handles entry, scale-out exits, stop management, and trade finalization."""

    def __init__(self, symbol_spec, journal=None, risk_mgr=None):
        self.spec = symbol_spec
        self.journal = journal
        self.risk = risk_mgr
        self._positions: dict[int, ManagedPosition] = {}
        self._lock = threading.RLock()

    def attach_services(self, journal=None, risk_mgr=None):
        if journal is not None:
            self.journal = journal
        if risk_mgr is not None:
            self.risk = risk_mgr

    # ── Helpers ────────────────────────────────────
    def _digits(self) -> int:
        return int(getattr(self.spec, "digits", 5))

    def _tick_size(self) -> float:
        return float(getattr(self.spec, "tick_size", 0.0) or self.spec.point)

    def _filling_type(self):
        """Pick a filling mode that the symbol supports."""
        if mt5 is None:
            return None
        filling_mode = int(getattr(self.spec, "filling_mode", 0) or 0)
        if filling_mode & 2:      # SYMBOL_FILLING_IOC
            return mt5.ORDER_FILLING_IOC
        if filling_mode & 1:      # SYMBOL_FILLING_FOK
            return mt5.ORDER_FILLING_FOK
        return mt5.ORDER_FILLING_RETURN

    def _round_price(self, price: float) -> float:
        return round(float(price), self._digits())

    def _normalize_volume(self, volume: float) -> float:
        """Floor a volume to the broker's lot step, or return 0 if below min."""
        volume = float(volume)
        step = float(getattr(self.spec, "volume_step", 0.0) or 0.0)
        min_vol = float(getattr(self.spec, "volume_min", 0.0) or 0.0)
        max_vol = float(getattr(self.spec, "volume_max", float("inf")) or float("inf"))
        if volume <= 0:
            return 0.0
        if step > 0:
            volume = math.floor(volume / step + 1e-9) * step
            text = f"{step:.10f}".rstrip("0").rstrip(".")
            decimals = len(text.split(".")[1]) if "." in text else 0
            volume = round(volume, decimals)
        if volume < min_vol:
            return 0.0
        return min(volume, max_vol)

    def _value_per_price_unit(self) -> float:
        """Account-currency P&L for a 1.0 price move on 1 lot."""
        tick_size = self._tick_size()
        tick_value = float(getattr(self.spec, "tick_value", 0.0) or 0.0)
        if tick_size > 0 and tick_value > 0:
            return tick_value / tick_size
        contract = float(getattr(self.spec, "trade_contract_size", 0.0) or 0.0)
        return contract

    def _sim_pnl(self, pos: ManagedPosition, volume: float, exit_price: float) -> float:
        if pos.direction == "long":
            price_move = exit_price - pos.entry_price
        else:
            price_move = pos.entry_price - exit_price
        return price_move * volume * self._value_per_price_unit()

    def _paper_commission(self, volume: float) -> float:
        return float(getattr(config, "PAPER_COMMISSION_PER_LOT", 0.0) or 0.0) * volume

    def _validate_initial_stops(self, direction: str, stop_loss: float, tick) -> tuple:
        """Reject stops that are on the wrong side of the spread or stops level."""
        if tick is None:
            return False, "No current tick"
        stops_level = int(getattr(self.spec, "stops_level", 0) or 0)
        point = float(self.spec.point)
        min_distance = stops_level * point
        bid = float(tick.bid)
        ask = float(tick.ask)
        if direction == "long":
            if stop_loss >= bid - min_distance:
                reason = (
                    f"SL {stop_loss:.5f} is not below bid {bid:.5f} "
                    f"by stops level {stops_level} points (spread too wide "
                    f"for a {config.STOP_TICKS}-tick stop)"
                )
                return False, reason
        else:
            if stop_loss <= ask + min_distance:
                reason = (
                    f"SL {stop_loss:.5f} is not above ask {ask:.5f} "
                    f"by stops level {stops_level} points (spread too wide "
                    f"for a {config.STOP_TICKS}-tick stop)"
                )
                return False, reason
        return True, "OK"

    # ── Entry ──────────────────────────────────────
    def open_trade(
        self,
        direction: str,
        volume: float,
        stop_loss: float,
        take_profits: List[float],
        risk_amount: float,
        signal_type: str = "",
        key_level: float = 0.0,
        confidence: float = 0.0,
    ) -> Optional[ManagedPosition]:
        """Send a market order, or simulate one in DRY_RUN mode."""
        if mt5 is None:
            log.error("MetaTrader5 package is not available — cannot open a trade")
            return None

        symbol = config.SYMBOL
        tick = mt5.symbol_info_tick(symbol)
        if tick is None:
            log.error("No tick for %s: %s", symbol, mt5.last_error())
            return None

        stop_loss = self._round_price(stop_loss)
        take_profits = [self._round_price(tp) for tp in take_profits]
        volume = self._normalize_volume(volume)
        if volume <= 0:
            log.error("Volume %.8f is below broker minimum/step", float(volume))
            return None

        ok, reason = self._validate_initial_stops(direction, stop_loss, tick)
        if not ok:
            log.warning("Entry rejected for %s: %s", symbol, reason)
            return None

        if direction == "long":
            order_type = mt5.ORDER_TYPE_BUY
            price = float(tick.ask)
        else:
            order_type = mt5.ORDER_TYPE_SELL
            price = float(tick.bid)

        if config.DRY_RUN:
            with self._lock:
                fake_ticket = int(_time.time() * 1000) % 10_000_000
                while fake_ticket in self._positions:
                    fake_ticket += 1
                pos = ManagedPosition(
                    ticket=fake_ticket,
                    direction=direction,
                    entry_price=price,
                    stop_loss=stop_loss,
                    take_profits=take_profits,
                    total_volume=volume,
                    remaining_volume=volume,
                    risk_amount=risk_amount,
                    signal_type=signal_type,
                    key_level=key_level,
                    confidence=confidence,
                    realized_pnl=-self._paper_commission(volume),
                )
                self._positions[fake_ticket] = pos
            log.info(
                "[DRY_RUN] Opened %s %.2f lots @ %.5f  SL=%.5f  TPs=%s",
                direction, volume, price, stop_loss, take_profits,
            )
            return pos

        before_tickets = set()
        try:
            existing = mt5.positions_get(symbol=symbol) or ()
            before_tickets = {p.ticket for p in existing}
        except Exception:
            pass

        request = {
            "action": mt5.TRADE_ACTION_DEAL,
            "symbol": symbol,
            "volume": volume,
            "type": order_type,
            "price": price,
            "sl": stop_loss,
            # Leave broker TP empty so TP1 does not close the full position.
            "tp": 0.0,
            "deviation": config.DEVIATION,
            "magic": config.MAGIC_NUMBER,
            "comment": "OFScalper entry",
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": self._filling_type(),
        }

        result = mt5.order_send(request)
        if result is None or result.retcode not in (
            mt5.TRADE_RETCODE_DONE,
            getattr(mt5, "TRADE_RETCODE_DONE_PARTIAL", mt5.TRADE_RETCODE_DONE),
        ):
            code = result.retcode if result else "None"
            log.error(
                "Order failed: retcode=%s  comment=%s",
                code, getattr(result, "comment", ""),
            )
            return None

        ticket = self._resolve_position_ticket(result, before_tickets, symbol)
        actual = self._get_actual_position(ticket)
        entry_price = float(actual.price_open) if actual else float(result.price)
        actual_volume = float(actual.volume) if actual else volume

        with self._lock:
            pos = ManagedPosition(
                ticket=ticket,
                direction=direction,
                entry_price=entry_price,
                stop_loss=stop_loss,
                take_profits=take_profits,
                total_volume=actual_volume,
                remaining_volume=actual_volume,
                risk_amount=risk_amount,
                signal_type=signal_type,
                key_level=key_level,
                confidence=confidence,
            )
            self._positions[ticket] = pos
        log.info(
            "Opened %s %.2f lots @ %.5f  ticket=%d  SL=%.5f",
            direction, actual_volume, entry_price, ticket, stop_loss,
        )
        return pos

    def _resolve_position_ticket(self, result, before_tickets: set, symbol: str) -> int:
        """Find the real position ticket after a market fill."""
        actual_positions = mt5.positions_get(symbol=symbol) or ()
        new_positions = [
            p for p in actual_positions
            if p.ticket not in before_tickets and int(getattr(p, "magic", 0)) == config.MAGIC_NUMBER
        ]
        if new_positions:
            return int(max(new_positions, key=lambda p: p.ticket).ticket)
        for p in actual_positions:
            if p.ticket == result.order:
                return int(p.ticket)
        return int(result.order)

    def _get_actual_position(self, ticket: int):
        if mt5 is None:
            return None
        try:
            positions = mt5.positions_get(ticket=ticket)
        except Exception as exc:
            log.error("positions_get(%s) error: %s", ticket, exc)
            return None
        if positions:
            return positions[0]
        return None

    # ── Manage ─────────────────────────────────────
    def manage_positions(self, tick, delta_reversing: bool = False):
        """Check floating positions for TP hits, SL/BE, broker close, or reversal.

        Accepts either an MT5 tick object (bid/ask) or a numeric price.
        """
        if tick is None:
            return
        if hasattr(tick, "bid"):
            bid = float(tick.bid)
            ask = float(getattr(tick, "ask", tick.bid))
        else:
            bid = ask = float(tick)

        with self._lock:
            for ticket, pos in list(self._positions.items()):
                if config.DRY_RUN:
                    self._manage_simulated(pos, bid, ask, delta_reversing)
                else:
                    self._manage_live(pos, bid, ask, delta_reversing)

    def _manage_simulated(self, pos: ManagedPosition, bid: float, ask: float, delta_reversing: bool):
        exit_side = bid if pos.direction == "long" else ask

        # Stop loss is checked first (conservative).
        if self._stop_hit(pos, bid, ask):
            fill = self._stop_fill(pos, bid, ask)
            reason = "BREAKEVEN" if self._is_breakeven_stop(pos) else "SL"
            self._close_simulated(pos, pos.remaining_volume, fill, reason)
            self._finalize_simulated(pos, reason, fill)
            return

        while pos.tp_stage < len(pos.take_profits) and pos.remaining_volume > 0:
            stage = pos.tp_stage
            if not self._tp_hit(pos, exit_side, stage):
                break
            fraction = config.TP_SPLIT[stage] if stage < len(config.TP_SPLIT) else 1.0
            if stage == len(pos.take_profits) - 1:
                close_vol = pos.remaining_volume
            else:
                close_vol = self._normalize_volume(pos.total_volume * fraction)
                if (
                    close_vol <= 0
                    or close_vol >= pos.remaining_volume
                    or pos.remaining_volume - close_vol < float(self.spec.volume_min)
                ):
                    log.info(
                        "[DRY_RUN] TP%d reached; lot size %.4f is too small to split — holding remainder",
                        stage + 1, pos.total_volume,
                    )
                    close_vol = 0.0

            if close_vol > 0:
                price = self._round_price(pos.take_profits[stage])
                self._close_simulated(pos, close_vol, price, f"TP{stage + 1}")
            pos.tp_stage = stage + 1

            if stage == 0:
                self._move_sl_to_breakeven(pos)
            if pos.remaining_volume <= 1e-12:
                pos.tp_stage = len(pos.take_profits)
                break

        if pos.tp_stage >= len(pos.take_profits) and pos.remaining_volume <= 1e-12:
            reason = f"TP{len(pos.take_profits)}"
            pos.close_reason = reason
            avg_exit = pos.exit_value / pos.realized_volume if pos.realized_volume > 0 else exit_side
            self._finalize_simulated(pos, reason, avg_exit)
            return

        if delta_reversing and pos.tp_stage >= 2 and pos.remaining_volume > 0:
            self._close_simulated(pos, pos.remaining_volume, exit_side, "EMERGENCY(delta reversal)")
            self._finalize_simulated(pos, "EMERGENCY(delta reversal)", exit_side)

    def _manage_live(self, pos: ManagedPosition, bid: float, ask: float, delta_reversing: bool):
        actual = self._get_actual_position(pos.ticket)
        if actual is None:
            # Could be broker SL/TP or a close sent a moment ago.
            self._finalize_live(pos, pos.close_reason or "BROKER_CLOSE")
            return

        # The broker is the source of truth for remaining volume and SL.
        pos.remaining_volume = float(actual.volume)
        actual_sl = float(getattr(actual, "sl", 0.0) or 0.0)
        if actual_sl > 0:
            pos.stop_loss = actual_sl

        if pos.tp_stage >= 1 and not pos.breakeven_moved:
            # Retry the breakeven move if the previous stop update was rejected.
            self._move_sl_to_breakeven(pos)

        exit_side = bid if pos.direction == "long" else ask
        while pos.tp_stage < len(pos.take_profits) and pos.remaining_volume > 0:
            stage = pos.tp_stage
            if not self._tp_hit(pos, exit_side, stage):
                break
            fraction = config.TP_SPLIT[stage] if stage < len(config.TP_SPLIT) else 1.0
            if stage == len(pos.take_profits) - 1:
                ok = self._close_fraction_live(pos, pos.remaining_volume, f"TP{stage + 1}")
            else:
                requested = self._normalize_volume(pos.total_volume * fraction)
                remaining_after = round(pos.remaining_volume - requested, 10)
                if (
                    requested <= 0
                    or requested >= pos.remaining_volume
                    or remaining_after < float(self.spec.volume_min)
                ):
                    log.info(
                        "TP%d reached; lot size %.4f cannot be split further — advancing",
                        stage + 1, pos.total_volume,
                    )
                    ok = True
                else:
                    ok = self._close_fraction_live(pos, requested, f"TP{stage + 1}")
            if not ok:
                break
            pos.tp_stage = stage + 1
            if stage == 0 and not pos.breakeven_moved:
                self._move_sl_to_breakeven(pos)
            if pos.remaining_volume <= 1e-12:
                pos.tp_stage = len(pos.take_profits)
                pos.close_reason = f"TP{stage + 1}"
                break

        if delta_reversing and pos.tp_stage >= 2 and pos.remaining_volume > 0:
            if self._close_fraction_live(pos, pos.remaining_volume, "EMERGENCY(delta reversal)"):
                pos.close_reason = "EMERGENCY(delta reversal)"

    def _tp_hit(self, pos: ManagedPosition, exit_side: float, stage: int) -> bool:
        if stage >= len(pos.take_profits):
            return False
        target = pos.take_profits[stage]
        if pos.direction == "long":
            return exit_side >= target - 1e-12
        return exit_side <= target + 1e-12

    def _stop_hit(self, pos: ManagedPosition, bid: float, ask: float) -> bool:
        if pos.direction == "long":
            return bid <= pos.stop_loss + 1e-12
        return ask >= pos.stop_loss - 1e-12

    def _stop_fill(self, pos: ManagedPosition, bid: float, ask: float) -> float:
        if pos.direction == "long":
            return min(bid, pos.stop_loss) if bid < pos.stop_loss else pos.stop_loss
        return max(ask, pos.stop_loss) if ask > pos.stop_loss else pos.stop_loss

    @staticmethod
    def _is_breakeven_stop(pos: ManagedPosition) -> bool:
        return pos.breakeven_moved and abs(pos.stop_loss - pos.entry_price) <= 1e-9

    def _close_simulated(self, pos: ManagedPosition, volume: float, price: float, label: str):
        volume = min(volume, pos.remaining_volume)
        if volume <= 0:
            return
        pnl = self._sim_pnl(pos, volume, price) - self._paper_commission(volume)
        pos.realized_pnl += pnl
        pos.realized_volume = round(pos.realized_volume + volume, 10)
        pos.exit_value += price * volume
        pos.remaining_volume = round(pos.remaining_volume - volume, 10)
        log.info(
            "[DRY_RUN] %s closed %.2f lots @ %.5f  P&L=%.2f  remaining=%.2f",
            label, volume, price, pnl, pos.remaining_volume,
        )

    def _close_fraction_live(self, pos: ManagedPosition, volume: float, label: str) -> bool:
        volume = self._normalize_volume(min(volume, pos.remaining_volume))
        if volume <= 0:
            return True

        tick = mt5.symbol_info_tick(config.SYMBOL)
        if tick is None:
            log.error("No tick for closing %s: %s", label, mt5.last_error())
            return False
        if pos.direction == "long":
            order_type = mt5.ORDER_TYPE_SELL
            price = float(tick.bid)
        else:
            order_type = mt5.ORDER_TYPE_BUY
            price = float(tick.ask)

        request = {
            "action": mt5.TRADE_ACTION_DEAL,
            "symbol": config.SYMBOL,
            "volume": volume,
            "type": order_type,
            "price": price,
            "position": pos.ticket,
            "deviation": config.DEVIATION,
            "magic": config.MAGIC_NUMBER,
            "comment": f"OFScalper {label}",
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": self._filling_type(),
        }
        result = mt5.order_send(request)
        done_codes = (mt5.TRADE_RETCODE_DONE, getattr(mt5, "TRADE_RETCODE_DONE_PARTIAL", mt5.TRADE_RETCODE_DONE))
        if result and result.retcode in done_codes:
            filled = float(getattr(result, "volume", 0.0) or volume)
            pos.remaining_volume = round(max(0.0, pos.remaining_volume - filled), 10)
            log.info(
                "Partial close %s: %.2f lots @ %.5f  remaining=%.2f",
                label, filled, float(result.price), pos.remaining_volume,
            )
            return True

        code = result.retcode if result else "None"
        comment = getattr(result, "comment", "") if result else ""
        log.error("Partial close %s failed: retcode=%s  %s", label, code, comment)
        return False

    def _move_sl_to_breakeven(self, pos: ManagedPosition) -> bool:
        """After TP1, move SL to entry and place broker TP at TP3."""
        if pos.breakeven_moved:
            return True
        new_sl = self._round_price(pos.entry_price)

        if config.DRY_RUN:
            pos.stop_loss = new_sl
            pos.breakeven_moved = True
            log.info("[DRY_RUN] SL moved to breakeven %.5f", new_sl)
            return True

        safety_tp = pos.take_profits[2] if len(pos.take_profits) > 2 else 0.0
        if self._set_stops_live(pos, new_sl, safety_tp):
            pos.stop_loss = new_sl
            pos.breakeven_moved = True
            log.info("SL moved to breakeven %.5f for ticket %d (safety TP=%.5f)",
                     new_sl, pos.ticket, safety_tp)
            return True
        log.error("Failed to move SL to breakeven for ticket %d — will retry", pos.ticket)
        return False

    def _set_stops_live(self, pos: ManagedPosition, new_sl: float, new_tp: float) -> bool:
        if mt5 is None:
            return False
        request = {
            "action": mt5.TRADE_ACTION_SLTP,
            "symbol": config.SYMBOL,
            "position": pos.ticket,
            "sl": self._round_price(new_sl),
            "tp": self._round_price(new_tp) if new_tp else 0.0,
            "magic": config.MAGIC_NUMBER,
        }
        result = mt5.order_send(request)
        if result and result.retcode == mt5.TRADE_RETCODE_DONE:
            return True
        code = result.retcode if result else "None"
        comment = getattr(result, "comment", "") if result else ""
        log.error("Failed to change stops for ticket %d: retcode=%s %s", pos.ticket, code, comment)
        return False

    def trail_stop(self, pos: ManagedPosition, new_sl: float):
        """Move SL further in favor of the trade."""
        if pos.direction == "long" and new_sl <= pos.stop_loss:
            return
        if pos.direction == "short" and new_sl >= pos.stop_loss:
            return
        if config.DRY_RUN:
            pos.stop_loss = new_sl
            log.info("[DRY_RUN] Trailing SL to %.5f", new_sl)
            return
        if self._set_stops_live(pos, new_sl, 0.0):
            pos.stop_loss = new_sl
            log.info("Trailing SL to %.5f for ticket %d", new_sl, pos.ticket)

    def _finalize_simulated(self, pos: ManagedPosition, reason: str, last_price: float):
        avg_exit = (
            pos.exit_value / pos.realized_volume
            if pos.realized_volume > 0 else float(last_price)
        )
        pnl = pos.realized_pnl
        self._notify_closed(pos, pnl, avg_exit, reason)
        with self._lock:
            self._positions.pop(pos.ticket, None)

    def _finalize_live(self, pos: ManagedPosition, reason: str = "CLOSED"):
        """Read actual position deals and journal the final P&L."""
        if mt5 is None:
            with self._lock:
                self._positions.pop(pos.ticket, None)
            return

        deals = mt5.history_deals_get(position=pos.ticket)
        if not deals:
            log.warning(
                "Position %d is gone but no history deals are available yet (retry next cycle)",
                pos.ticket,
            )
            return

        out_entries = {
            getattr(mt5, "DEAL_ENTRY_OUT", 1),
            getattr(mt5, "DEAL_ENTRY_OUT_BY", 3),
            getattr(mt5, "DEAL_ENTRY_INOUT", 2),
        }
        closing = [
            d for d in deals
            if int(getattr(d, "entry", -1)) in out_entries
            and int(getattr(d, "type", -1)) in (getattr(mt5, "DEAL_TYPE_BUY", 0), getattr(mt5, "DEAL_TYPE_SELL", 1))
        ]
        if not closing:
            log.warning("No closing deals yet for position %d (retry next cycle)", pos.ticket)
            return

        exit_volume = sum(float(d.volume) for d in closing)
        avg_exit = (
            sum(float(d.price) * float(d.volume) for d in closing) / exit_volume
            if exit_volume > 0 else pos.entry_price
        )
        closing_sorted = sorted(closing, key=lambda d: float(getattr(d, "time", 0) or 0))
        last_exit_price = float(closing_sorted[-1].price)
        pnl = sum(
            float(getattr(d, "profit", 0.0) or 0.0)
            + float(getattr(d, "commission", 0.0) or 0.0)
            + float(getattr(d, "fee", 0.0) or 0.0)
            + float(getattr(d, "swap", 0.0) or 0.0)
            for d in deals
        )

        final_reason = reason
        if final_reason == "BROKER_CLOSE":
            tolerance = max(self.spec.point * 2, 1e-9)
            if pos.breakeven_moved and abs(last_exit_price - pos.entry_price) <= tolerance:
                final_reason = f"TP{pos.tp_stage}+BREAKEVEN" if pos.tp_stage >= 1 else "BREAKEVEN"
            elif pos.breakeven_moved and len(pos.take_profits) > 2 and abs(last_exit_price - pos.take_profits[2]) <= tolerance:
                final_reason = "BROKER_TP"
            elif (pos.direction == "long" and last_exit_price <= pos.stop_loss + tolerance) or (
                pos.direction == "short" and last_exit_price >= pos.stop_loss - tolerance
            ):
                final_reason = "SL"
            else:
                final_reason = "BROKER_CLOSE"

        self._notify_closed(pos, pnl, avg_exit, final_reason)
        with self._lock:
            self._positions.pop(pos.ticket, None)

    def _notify_closed(self, pos: ManagedPosition, pnl: float, exit_price: float, reason: str):
        log.info(
            "Position closed: ticket=%d %s  P&L=%.2f  avg_exit=%.5f  reason=%s",
            pos.ticket, pos.direction, pnl, exit_price, reason,
        )
        if self.journal is not None:
            self.journal.log_trade(
                symbol=config.SYMBOL,
                direction=pos.direction,
                signal_type=pos.signal_type,
                key_level=pos.key_level,
                confidence=pos.confidence,
                entry_price=pos.entry_price,
                stop_loss=pos.initial_stop_loss or pos.stop_loss,
                take_profits=pos.take_profits,
                volume=pos.total_volume,
                exit_price=exit_price,
                pnl=pnl,
                risk_amount=pos.risk_amount,
                exit_reason=reason,
                opened_at=pos.opened_at,
            )
        if self.risk is not None:
            self.risk.record_trade(pnl, pos.risk_amount)

    # ── Emergency close ────────────────────────────
    def _emergency_close(self, pos: ManagedPosition, reason: str = "emergency",
                         bid: Optional[float] = None, ask: Optional[float] = None):
        if pos.remaining_volume <= 1e-12 and not config.DRY_RUN:
            return
        label = f"EMERGENCY({reason})"
        if config.DRY_RUN:
            if bid is None or ask is None:
                tick = mt5.symbol_info_tick(config.SYMBOL) if mt5 is not None else None
                if tick is None:
                    log.error("No tick for emergency close of ticket %d", pos.ticket)
                    return
                bid, ask = float(tick.bid), float(tick.ask)
            exit_side = bid if pos.direction == "long" else ask
            self._close_simulated(pos, pos.remaining_volume, exit_side, label)
            self._finalize_simulated(pos, label, exit_side)
            return

        if self._close_fraction_live(pos, pos.remaining_volume, label):
            pos.close_reason = label

    def emergency_close_all(self, reason: str = "shutdown"):
        """Close every managed position and journal the results before exit."""
        with self._lock:
            positions = list(self._positions.values())
        if not positions:
            return

        tick = mt5.symbol_info_tick(config.SYMBOL) if mt5 is not None else None
        bid = float(tick.bid) if tick else None
        ask = float(tick.ask) if tick else None
        for pos in positions:
            self._emergency_close(pos, reason, bid, ask)

        if config.DRY_RUN:
            return

        # Give MT5 a short moment to post closing deals, then finalize each one.
        deadline = _time.time() + 2.0
        pending = [pos for pos in positions if pos.ticket in self._positions]
        while pending and _time.time() < deadline:
            still_open = []
            for pos in pending:
                if self._get_actual_position(pos.ticket) is None:
                    self._finalize_live(pos, pos.close_reason or f"EMERGENCY({reason})")
                else:
                    still_open.append(pos)
            pending = still_open
            if pending:
                _time.sleep(0.1)
        for pos in pending:
            log.error("Ticket %d did not close during emergency close-all", pos.ticket)
        with self._lock:
            self._positions.clear()

    # ── Queries ────────────────────────────────────
    def has_open_positions(self) -> bool:
        with self._lock:
            return len(self._positions) > 0

    def get_positions(self) -> List[ManagedPosition]:
        with self._lock:
            return list(self._positions.values())

    # ── Price helpers ──────────────────────────────
    def compute_tp_levels(self, entry: float, direction: str) -> List[float]:
        tick = self._tick_size()
        if direction == "long":
            prices = [entry + n * tick for n in (config.TP1_TICKS, config.TP2_TICKS, config.TP3_TICKS)]
        else:
            prices = [entry - n * tick for n in (config.TP1_TICKS, config.TP2_TICKS, config.TP3_TICKS)]
        return [self._round_price(p) for p in prices]

    def compute_sl(self, entry: float, direction: str) -> float:
        tick = self._tick_size()
        if direction == "long":
            return self._round_price(entry - config.STOP_TICKS * tick)
        return self._round_price(entry + config.STOP_TICKS * tick)
