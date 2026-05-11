# Copyright 2021 Optiver Asia Pacific Pty. Ltd.
#
# This file is part of Ready Trader Go.
#
#     Ready Trader Go is free software: you can redistribute it and/or
#     modify it under the terms of the GNU Affero General Public License
#     as published by the Free Software Foundation, either version 3 of
#     the License, or (at your option) any later version.
#
#     Ready Trader Go is distributed in the hope that it will be useful,
#     but WITHOUT ANY WARRANTY; without even the implied warranty of
#     MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
#     GNU Affero General Public License for more details.
#
#     You should have received a copy of the GNU Affero General Public
#     License along with Ready Trader Go.  If not, see
#     <https://www.gnu.org/licenses/>.
import asyncio
import itertools
from turtle import position

from typing import List

from ready_trader_go import BaseAutoTrader, Instrument, Lifespan, MAXIMUM_ASK, MINIMUM_BID, Side
# from ready_trader_go import order_book # added by us
import ready_trader_go
import numpy as np 
import pandas as pd
import matplotlib.pyplot as plt


LOT_SIZE = 10
POSITION_LIMIT = 100
TICK_SIZE_IN_CENTS = 100
NUM_DAY_STORE = 30
# futures = 0, etf = 1
# futures_book = order_book.OrderBook(0, -0.0001, 0.0002) 
# etf_book = order_book.OrderBook(1, -0.0001, 0.0002)


class AutoTrader(BaseAutoTrader):
    """Example Auto-trader.

    When it starts this auto-trader places ten-lot bid and ask orders at the
    current best-bid and best-ask prices respectively. Thereafter, if it has
    a long position (it has bought more lots than it has sold) it reduces its
    bid and ask prices. Conversely, if it has a short position (it has sold
    more lots than it has bought) then it increases its bid and ask prices.
    """

    def __init__(self, loop: asyncio.AbstractEventLoop, team_name: str, secret: str):
        """Initialise a new instance of the AutoTrader class."""
        super().__init__(loop, team_name, secret)
        self.order_ids = itertools.count(1)
        self.bids = set()
        self.asks = set()
        self.ask_id = self.ask_price = self.bid_id = self.bid_price = self.position = self.last_midpoint_price = self.filled_buy = self.filled_ask = self.last_bid_price = self.last_ask_price = 0
        self.stored_prices = np.array([])
        self.df = 0
        self.conditions_met_buy = False
        self.tracked_for_buy = {"macd": [], "price":[], "ticks_passed":0}
        self.conditions_met_sell = False
        self.tracked_for_sell = {"macd": [], "price":[], "ticks_passed":0}

    def on_error_message(self, client_order_id: int, error_message: bytes) -> None:
        """Called when the exchange detects an error.

        If the error pertains to a particular order, then the client_order_id
        will identify that order, otherwise the client_order_id will be zero.
        """
        self.logger.warning("error with order %d: %s", client_order_id, error_message.decode())
        if client_order_id != 0:
            self.on_order_status_message(client_order_id, 0, 0, 0)

    def on_hedge_filled_message(self, client_order_id: int, price: int, volume: int) -> None:
        """Called when one of your hedge orders is filled, partially or fully.

        The price is the average price at which the order was (partially) filled,
        which may be better than the order's limit price. The volume is
        the number of lots filled at that price.

        If the order was unsuccessful, both the price and volume will be zero.
        """
        # self.logger.info("received hedge filled for order %d with average price %d and volume %d", client_order_id,
                        #  price, volume)
    def get_sma(self, prices, rate):
        return prices.rolling(rate).mean()

    def get_bbs(self, prices, dev, rate=20):
        sma = self.get_sma(prices, rate)
        std = prices.rolling(rate).std()
        bollinger_up = sma + std*dev  # Calculate top band
        bollinger_down = sma - std*dev # Calculate bottom band
        return bollinger_up, bollinger_down

    def get_macd(self, price, slow, fast, smooth):
        exp1 = price.ewm(span = fast, adjust = False).mean()
        exp2 = price.ewm(span = slow, adjust = False).mean()
        macd = pd.DataFrame(exp1 - exp2).rename(columns = {'price':'macd'})
        signal = pd.DataFrame(macd.ewm(span = smooth, adjust = False).mean()).rename(columns = {'macd':'signal'})
        hist = pd.DataFrame(macd['macd'] - signal['signal']).rename(columns = {0:'hist'})
        frames =  [macd, signal, hist]
        df = pd.concat(frames, join = 'inner', axis = 1)
        return df

    def get_rsi(self, price, periods = 14, ema = True):
        """
        Returns a pd.Series with the relative strength index.
        """
        close_delta = price.diff()

        # Make two series: one for lower closes and one for higher closes
        up = close_delta.clip(lower=0)
        down = -1 * close_delta.clip(upper=0)
        
        if ema == True:
            # Use exponential moving average
            ma_up = up.ewm(com = periods - 1, adjust=True, min_periods = periods).mean()
            ma_down = down.ewm(com = periods - 1, adjust=True, min_periods = periods).mean()
        else:
            # Use simple moving average
            ma_up = up.rolling(window = periods, adjust=False).mean()
            ma_down = down.rolling(window = periods, adjust=False).mean()
            
        rsi = ma_up / ma_down
        rsi = 100 - (100/(1 + rsi))
        return rsi

    def on_order_book_update_message(self, instrument: int, sequence_number: int, ask_prices: List[int],
                                     ask_volumes: List[int], bid_prices: List[int], bid_volumes: List[int]) -> None:
        """Called periodically to report the status of an order book.

        The sequence number can be used to detect missed or out-of-order
        messages. The five best available ask (i.e. sell) and bid (i.e. buy)
        prices are reported along with the volume available at each of those
        price levels.
        """
        # # 4am attempt
        # midpoint_price = (bid_prices[-1] + ask_prices[-1])/2.0
        # if not instrument == Instrument.ETF or midpoint_price == 0:
        #     return
        # self.stored_prices = np.append(self.stored_prices, [midpoint_price])
        # # self.logger.info(self.stored_prices)
        # if len(self.stored_prices) < NUM_DAY_STORE:
        #     return
        # self.df = pd.DataFrame(self.stored_prices, columns=["price"])
        # # bands = self.get_sma(self.df['price'].iloc[-(NUM_DAY_STORE + 1):-1], 20) # Get 20 day SMA
        # # bollinger_up, bollinger_down = self.get_bbs(self.df["price"].iloc[-(NUM_DAY_STORE): -1])
        # bollinger_up_enter, bollinger_down_enter = self.get_bbs(self.df["price"], 1)
        # bollinger_up_exit, bollinger_down_exit = self.get_bbs(self.df["price"], 4)
        # bollinger_up_stop, bollinger_down_stop = self.get_bbs(self.df["price"], 2)

        # if int(self.df.count() < 2* NUM_DAY_STORE):
        #     return
        # bb_down_enter = int(bollinger_down_enter.iloc[-1])
        # bb_down_exit = int(bollinger_down_exit.iloc[-1])
        # bb_down_stop = int(bollinger_down_stop.iloc[-1])
        # price = int(self.df.iloc[-1])
        # bb_up_enter= int(bollinger_up_enter.iloc[-1])
        # bb_up_exit= int(bollinger_up_exit.iloc[-1])
        # bb_up_stop= int(bollinger_up_stop.iloc[-1])
        # macd = self.get_macd(self.df["price"].iloc[-27: -1], 26, 12, 9)
        # macd_hist=macd['hist']
        # rsi = self.get_rsi(self.df["price"].iloc[-20:-1])   
        # rsi_indicator = rsi.iloc[-1]
        # # if int(self.df.count()) < 120:
        # #     return
        # # logic for opening long position
        # if self.position == 0: # no order yet
        #     # if price < bb_down and self.last_midpoint_price > bb_down and rsi_indicator < 30: # using rsi
        #     # price macd bb rsi
        #     if self.conditions_met_buy == True:
        #         if self.tracked_for_buy['ticks_passed'] == 5 and len(self.tracked_for_buy['macd']) >= 2:
        #             new = self.tracked_for_buy['price'][-1]
        #             old = self.tracked_for_buy['price'][0]
        #             # if (new-old)/old >= 0.005 and self.tracked_for_buy['macd'][-1] > self.tracked_for_buy['macd'][-2]:
        #             if (new-old)/old >= 0.005 :
        #                 print(f"Entering long trade at ${price} due to indicators")
        #                 self.bid_id = next(self.order_ids)
        #                 self.send_insert_order(self.bid_id, Side.BUY, ask_prices[0], LOT_SIZE, Lifespan.FILL_AND_KILL)
        #                 self.bids.add(self.bid_id)
        #                 self.conditions_met_buy = False
        #                 self.tracked_for_buy = {"macd": [], "price":[], "ticks_passed":0}
        #             else:
        #                 print("Confluence not found for long")
        #                 self.conditions_met_buy = False
        #                 self.tracked_for_buy = {"macd": [], "price":[], "ticks_passed":0}
        #         else:
        #             self.tracked_for_buy['macd'].append(macd_hist.iloc[-1])
        #             self.tracked_for_buy['price'].append(price)
        #             self.tracked_for_buy['ticks_passed'] = self.tracked_for_buy['ticks_passed'] + 1
        #     # elif ask_prices[0] <= bb_down_enter and self.last_ask_price> bb_down_enter and rsi_indicator > 40 :
        #     elif rsi_indicator > 30 and macd_hist.iloc[-1] > macd_hist.iloc[-2]:
        #     # elif rsi_indicator < 30:
        #     # elif ask_prices[0] <= bb_down_enter and self.last_ask_price > bb_down_enter and rsi_indicator < 30:
        #     # elif True:
        #         print('buy conditions have been set to true')
        #         self.conditions_met_buy = True
        #         self.tracked_for_buy['macd'].append(macd_hist.iloc[-1])
        #         self.tracked_for_buy['price'].append(price)
        #         self.tracked_for_buy['ticks_passed'] = self.tracked_for_buy['ticks_passed'] + 1
        #         # opening order
        #     # logic for opening short position
        #     if self.conditions_met_sell == True: 
        #         if self.tracked_for_sell['ticks_passed'] == 5 and len(self.tracked_for_sell['macd']) >=2:
        #             # if self.tracked_for_sell['price'][0]/1.025 >= self.tracked_for_sell['price'][-1] and self.tracked_for_sell['macd'][-1] < self.tracked_for_sell['macd'][-2]:
        #             new = self.tracked_for_sell['price'][-1]
        #             old = self.tracked_for_sell['price'][0]
        #             # if (new - old)/(old) <= -0.005 and self.tracked_for_sell['macd'][-1] < self.tracked_for_sell['macd'][-2]:
        #             if (new - old)/(old) <= -0.005:
        #                 print(f"Entering short trade at ${price} due to indicators")
        #                 self.ask_id = next(self.order_ids)
        #                 self.send_insert_order(self.ask_id, Side.SELL, bid_prices[0], LOT_SIZE, Lifespan.FILL_AND_KILL)
        #                 self.asks.add(self.ask_id)
        #                 self.conditions_met_sell = False
        #                 self.tracked_for_sell = {"macd": [], "price":[], "ticks_passed":0}
        #             else:
        #                 print("confluence not found for short")
        #                 self.conditions_met_sell = False
        #                 self.tracked_for_sell = {"macd": [], "price":[], "ticks_passed":0}
        #         else:
        #             self.tracked_for_sell['macd'].append(macd_hist.iloc[-1])
        #             self.tracked_for_sell['price'].append(price)
        #             self.tracked_for_sell['ticks_passed'] = self.tracked_for_sell['ticks_passed'] + 1
        #     # elif price >= bb_up_enter and self.last_midpoint_price < bb_up_enter and rsi_indicator > 70:
        #     # elif rsi_indicator > 70:
        #     # elif price >= bb_up and self.last_midpoint_price < bb_up:
        #     # elif bid_prices[0] >= bb_up_enter and self.last_bid_price < bb_up_enter and rsi_indicator > 70:
        #     elif rsi_indicator < 70 and macd_hist.iloc[-1] < macd_hist.iloc[-2]:
        #     # elif True:
        #         print('sell conditions set to true')
        #         self.conditions_met_sell = True
        #         self.tracked_for_sell['macd'].append(macd_hist.iloc[-1])
        #         self.tracked_for_sell['price'].append(price)
        #         self.tracked_for_sell['ticks_passed'] = self.tracked_for_sell['ticks_passed'] + 1
            

                
        #         # print(f"sending sell order at ${ask_prices[0]} due to indicators")
        # elif self.position != 0: # we already have an order
        #     if self.position > 0 : # liquidate long order
        #         if price > bb_up_exit and self.last_midpoint_price < bb_up_exit and price > self.filled_buy or price <= bb_down_stop:
        #         # if macd_hist.iloc[-1] < macd_hist.iloc[-2]:
        #             print(f"exiting trade at ${price}")
        #             self.ask_id= next(self.order_ids)
        #             self.send_insert_order(self.ask_id, Side.SELL, bid_prices[0], abs(self.position), Lifespan.FILL_AND_KILL)
        #             self.asks.add(self.ask_id)
        #             # print(f"selling long position at ${bid_prices[0]}")
        #             if (price <= bb_up_stop):
        #                 print('stop loss hit on selling long position')
        #     elif self.position < 0: # buy back short
        #         if price < bb_down_exit and self.last_midpoint_price > bb_down_exit and price < self.filled_ask or price >= bb_up_stop:
        #             print(f"exiting trade at ${price}")
        #             self.bid_id = next(self.order_ids)
        #             self.send_insert_order(self.bid_id, Side.BUY, ask_prices[0], abs(self.position), Lifespan.FILL_AND_KILL)
        #             self.bids.add(self.bid_id)
        #             # print(f"buying back short at ${bid_prices[0]}")
        #             if (price >= bb_up_stop):
        #                 print('stop loss hit on buying back short')
        # # TO DO: 
        # # ADD HEDGING WITH GABE IF POSSIBLE 


        # self.last_midpoint_price = price
        # self.last_ask_price = ask_prices[0]
        # self.last_bid_price = bid_prices[0]
        # # if int(self.df.count()) == 200:
        # #     plt.title('Bollinger Bands')
        # #     plt.xlabel('Ticks')
        # #     plt.ylabel('Closing Prices')
        # #     plt.plot(self.df, label='Closing Prices')
        # #     plt.plot(bollinger_up_enter, label='Bollinger Up', c='g')
        # #     plt.plot(bollinger_down_enter, label='Bollinger Down', c='r')
        # #     plt.plot(bollinger_up_exit, label='Bollinger Up', c='b')
        # #     plt.plot(bollinger_down_exit, label='Bollinger Down', c='b')
        # #     plt.plot(bollinger_up_stop, label='Bollinger Up', c='b')
        # #     plt.plot(bollinger_down_stop, label='Bollinger Down', c='b')
        # #     plt.legend()
        # #     plt.show()

 #\====================================================       

        self.logger.info("received order book for instrument %d with sequence number %d", instrument,
                         sequence_number)
        self.logger.info(f"\nOrder IDs: {self.order_ids} \nBids: {self.bids} \nAsks: {self.asks} \nAsk ID: {self.ask_id}\nAsk Price: {self.ask_price}\nBid ID: {self.bid_id}\nBid Price: {self.bid_price}\nPosition: {self.position}")
        
        if instrument == Instrument.ETF:
            price_adjustment = - (self.position // LOT_SIZE) * TICK_SIZE_IN_CENTS
            new_bid_price = bid_prices[0] + price_adjustment if bid_prices[0] != 0 else 0
            new_ask_price = ask_prices[0] + price_adjustment if ask_prices[0] != 0 else 0

            best_bid_vol = bid_volumes[0]
            best_ask_vol = ask_volumes[0]
            # if self.bid_id != 0 and new_bid_price not in (self.bid_price, 0):
            #     self.send_cancel_order(self.bid_id)
            #     self.bid_id = 0
            # if self.ask_id != 0 and new_ask_price not in (self.ask_price, 0):
            #     self.send_cancel_order(self.ask_id)
            #     self.ask_id = 0

            if self.bid_id == 0 and new_bid_price != 0 and best_bid_vol >= 2.0 * best_ask_vol:
                self.bid_id = next(self.order_ids)
                self.bid_price = new_bid_price
                self.send_insert_order(self.bid_id, Side.BUY, new_bid_price, LOT_SIZE, Lifespan.GOOD_FOR_DAY)
                self.bids.add(self.bid_id)
                self.logger.info(f"\nSending buy order with ID: {self.bid_id}")
                # self.logger.info(f"\n BUY ORDER SENT. ID={self.bid_id}, Price={new_bid_price}. Asks: {self.asks}. Position: {}\n")

            if self.ask_id == 0 and new_ask_price != 0 and best_ask_vol >= 0.5 * best_bid_vol:
                self.ask_id = next(self.order_ids)
                self.ask_price = new_ask_price
                self.send_insert_order(self.ask_id, Side.SELL, new_ask_price, LOT_SIZE, Lifespan.GOOD_FOR_DAY)
                self.asks.add(self.ask_id)
                self.logger.info(f"\nSending sell order with ID: {self.ask_id}")
                # self.logger.info(f"\n SELL ORDER SENT. ID={self.ask_id}, Price={new_ask_price}. Asks: {self.asks}. Position:{self.position}\n")


        # price_adjustment = - (self.position // LOT_SIZE) * TICK_SIZE_IN_CENTS
        # new_bid_price = bid_prices[0] + price_adjustment if bid_prices[0] != 0 else 0
        # new_ask_price = ask_prices[0] + price_adjustment if ask_prices[0] != 0 else 0
        # price = (bid_prices[-1] + ask_prices[-1]) / (2.0 * 100)
        # if price == 0:
        #     print('price = 0 ')
        #     return
        # best_bid_vol = bid_volumes[0]
        # best_ask_vol = ask_volumes[0]
        # # print("Best ask:", best_ask_vol, "\t Best bid", best_bid_vol)
        # print(self.position)
        # if self.order_sent == False:
        #     if (best_bid_vol >= 1.5 *best_ask_vol):
        #         print("insert order sent to buy!")
        #         self.send_insert_order(self.bid_id, Side.BUY,new_bid_price, LOT_SIZE, Lifespan.GOOD_FOR_DAY)
        #         self.bids.add(self.bid_id)
        # elif self.order_sent == True:
        #     if (best_ask_vol >= 0.8 * best_bid_vol):
        #         print("insert order sent to sell!")
        #         self.send_insert_order(self.ask_id, Side.SELL,new_ask_price, LOT_SIZE, Lifespan.GOOD_FOR_DAY)

        # if instrument == Instrument.FUTURE:
        #     price_adjustment = - (self.position // LOT_SIZE) * TICK_SIZE_IN_CENTS
        #     new_bid_price = bid_prices[0] + price_adjustment if bid_prices[0] != 0 else 0
        #     new_ask_price = ask_prices[0] + price_adjustment if ask_prices[0] != 0 else 0

        #     if self.bid_id != 0 and new_bid_price not in (self.bid_price, 0):
        #         self.send_cancel_order(self.bid_id)
        #         self.bid_id = 0
        #     if self.ask_id != 0 and new_ask_price not in (self.ask_price, 0):
        #         self.send_cancel_order(self.ask_id)
        #         self.ask_id = 0

        #     if self.bid_id == 0 and new_bid_price != 0 and self.position < POSITION_LIMIT:
        #         self.bid_id = next(self.order_ids)
        #         self.bid_price = new_bid_price
        #         self.send_insert_order(self.bid_id, Side.BUY, new_bid_price, LOT_SIZE, Lifespan.GOOD_FOR_DAY)
        #         self.bids.add(self.bid_id)

        #     if self.ask_id == 0 and new_ask_price != 0 and self.position > -POSITION_LIMIT:
        #         self.ask_id = next(self.order_ids)
        #         self.ask_price = new_ask_price
        #         self.send_insert_order(self.ask_id, Side.SELL, new_ask_price, LOT_SIZE, Lifespan.GOOD_FOR_DAY)
        #         self.asks.add(self.ask_id)

    def on_order_filled_message(self, client_order_id: int, price: int, volume: int) -> None:
        """Called when when of your orders is filled, partially or fully.

        The price is the price at which the order was (partially) filled,
        which may be better than the order's limit price. The volume is
        the number of lots filled at that price.
        """
        # self.logger.info("received order filled for order %d with price %d and volume %d", client_order_id,
        #                  price, volume)
        if client_order_id in self.bids:
            self.position += volume
            # print(f"buy order filled for ${price}")
            self.filled_buy = price

            # self.send_hedge_order(next(self.order_ids), Side.ASK, MINIMUM_BID, volume)
        elif client_order_id in self.asks:
            self.position -= volume
            # print(f"sell order filled for ${price}")
            self.filled_ask = price
            # self.send_hedge_order(next(self.order_ids), Side.BID,
            #                       MAXIMUM_ASK//TICK_SIZE_IN_CENTS*TICK_SIZE_IN_CENTS, volume)
        # self.logger.info(f"\nORDER HAS BEEN FILLED\nOrder IDs: {self.order_ids}\nBids: {self.bids} \nAsks: {self.asks} \nAsk ID: {self.ask_id}\nAsk Price: {self.ask_price}\nBid ID: {self.bid_id}\nBid Price: {self.bid_price}\nPosition: {self.position}")
        # print(f"Order ({client_order_id}) filled with price {price} and volume {volume}.")

    def on_order_status_message(self, client_order_id: int, fill_volume: int, remaining_volume: int,
                                fees: int) -> None:
        """Called when the status of one of your orders changes.

        The fill_volume is the number of lots already traded, remaining_volume
        is the number of lots yet to be traded and fees is the total fees for
        this order. Remember that you pay fees for being a market taker, but
        you receive fees for being a market maker, so fees can be negative.

        If an order is cancelled its remaining volume will be zero.
        """
        self.logger.info("received order status for order %d with fill volume %d remaining %d and fees %d",
                         client_order_id, fill_volume, remaining_volume, fees)
        if remaining_volume == 0:
            if client_order_id == self.bid_id:
                self.bid_id = 0
            elif client_order_id == self.ask_id:
                self.ask_id = 0

            # It could be either a bid or an ask
            self.bids.discard(client_order_id)
            self.asks.discard(client_order_id)

    def on_trade_ticks_message(self, instrument: int, sequence_number: int, ask_prices: List[int],
                               ask_volumes: List[int], bid_prices: List[int], bid_volumes: List[int]) -> None:
        """Called periodically when there is trading activity on the market.

        The five best ask (i.e. sell) and bid (i.e. buy) prices at which there
        has been trading activity are reported along with the aggregated volume
        traded at each of those price levels.

        If there are less than five prices on a side, then zeros will appear at
        the end of both the prices and volumes arrays.
        """
        # self.logger.info("received trade ticks for instrument %d with sequence number %d", instrument,
                        #  sequence_number)
