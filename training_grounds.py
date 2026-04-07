import numpy as np
import gymnasium as gym
import pandas as pd
import indicators
import gym_trading_env
import rtg_pg
import datetime as dt
from sklearn.model_selection import TimeSeriesSplit
import random
import matplotlib.pyplot as plt


def stock_data_curation(ticker="JPM",
                        sd=dt.datetime(2000, 1, 1),
                        ed=dt.datetime(2013, 1, 1)):
    """
    I might need to remove the last section for validation/testing or create a cross validation for time series
    """
    df_stk_data = pd.read_csv("data/{}.csv".format(ticker), parse_dates=["Date"], index_col="Date")
    df_stk_data.sort_index(inplace=True)
    df_stk_data.dropna(inplace=True)
    df_stk_data.drop_duplicates(inplace=True)

    df_stk_data["feature_close"] = df_stk_data["close"].pct_change()
    df_stk_data["feature_open"] = df_stk_data["open"] / df_stk_data["close"]
    df_stk_data["feature_high"] = df_stk_data["high"] / df_stk_data["close"]
    df_stk_data["feature_low"] = df_stk_data["low"] / df_stk_data["close"]
    df_stk_data["feature_volume"] = df_stk_data["volume"] / df_stk_data["volume"].rolling(7 * 24).max()

    df_stk_data["feature_bb_value"] = indicators.bb_value(sd=sd, ed=ed)
    df_stk_data["feature_momentum"] = indicators.momentum(sd=sd, ed=ed)
    df_stk_data["feature_SMA"] = indicators.SMA(sd=sd, ed=ed)
    df_stk_data["feature_EMA"] = indicators.EMA(sd=sd, ed=ed)
    df_stk_data["feature_MACD"] = indicators.MACD(sd=sd, ed=ed)
    df_stk_data.dropna(inplace=True)

    return df_stk_data


def create_environment(df, portfolio_value=1000, verbose=False):
    return gym.make("TradingEnv",
                    name="JBM",
                    df=df,  # Your dataset with your custom features
                    positions=[-1, 0, 1],  # -1 (=SHORT), 0(=OUT), +1 (=LONG)
                    trading_fees=0.01 / 100,  # 0.01% per stock buy / sell (Binance fees)
                    borrow_interest_rate=0.0003 / 100,  # 0.0003% per timestep (one timestep = 1h here)
                    portfolio_initial_value=portfolio_value,
                    verbose=verbose
                    )
    # for syan W the actions were previously Buy, Sell, Nothing. But for some reason the default value is 4


if __name__ == '__main__':

    portfolio_value = 1000
    plot = True
    splits = 6

    fig, axs = plt.subplots(4,sharex=True,sharey=True)
    train_graph_color = (random.random(), random.random(), random.random())
    val_graph_color = (random.random(), random.random(), random.random())
    fig.suptitle("portfolio gain")

    """
    for training, I would like to create a new model per validation set, once I find the correct size of data and 
    hyper parameters, than I can just train completely and then test?  
    """

    stock_df = stock_data_curation()
    tscv = TimeSeriesSplit(n_splits=splits)
    plotNum = 0
    for epochs in range(50,250,50):
        print(epochs)
        val_x_graph_values = []
        val_y_graph_value = []

        for i, (train_index, val_index) in enumerate(tscv.split(stock_df)):
            train_df = stock_df[train_index[0]:train_index[-1]]
            val_df = stock_df[val_index[0]:val_index[-1]]

            trading_train_env = create_environment(df=train_df, portfolio_value=portfolio_value, verbose=False)
            the_rtg_pg = rtg_pg.Rtg_Pg(trading_train_env)
            train_x_graph_values, train_y_graph_values = the_rtg_pg.train(epochs=epochs, plot=plot,
                                                                          initial_port_value=portfolio_value)

            if i == splits - 1:
                axs[plotNum].plot(train_x_graph_values, train_y_graph_values, color=train_graph_color,
                         label="epoch train: %d" % epochs)

            trading_val_env = create_environment(df=val_df, portfolio_value=portfolio_value, verbose=False)
            par_val_x_graph_values, par_val_y_graph_value = the_rtg_pg.predict(the_env=trading_val_env,
                                                                               initial_port_value=portfolio_value,
                                                                               plot=plot)
            val_x_graph_values.append(par_val_x_graph_values)
            val_y_graph_value.append(par_val_y_graph_value)

        val_x_graph_values = sum(val_x_graph_values, [])
        val_y_graph_value = sum(val_y_graph_value, [])
        axs[plotNum].plot(val_x_graph_values, val_y_graph_value, color=val_graph_color, label="epoch val: %d" % epochs)
        plotNum += 1
    # print(val_x_graph_values)

    if plot:
        plt.legend()
        plt.show()
    print("complete")
