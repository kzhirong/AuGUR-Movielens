"""
From train.csv/holdout.csv to sasrec_format
It may change source files
"""

import pandas as pd
import numpy as np
import os
import sys
import warnings
warnings.filterwarnings('ignore')

from typing import List, Optional


from absl import flags, app
def delete_flags(FLAGS, keys_to_delete: List[str]) -> None:  # pyre-ignore [2]
    keys = [key for key in FLAGS._flags()]
    for key in keys:
        if key in keys_to_delete:
            delattr(FLAGS, key)


delete_flags(flags.FLAGS, ["source_folder"])

flags.DEFINE_string("source_folder", "../transformers_benchmark/data/",
"""
data folder with ./<split>/train.csv, ./<split>/holdout.csv files
""")#new

FLAGS = flags.FLAGS 
# FLAGS(sys.argv)


def from_rectools_to_sasrec_format(df_train, df_holdout):
    def add_target_last_interaction(df, df_holdout):
        df1 = df.merge(df_holdout, on = 'user_id')
        df1['sequence_item_ids'] += ',' + df1.item_id.astype(str)
        df1['sequence_timestamps'] += ',' + df1.timestamp.astype(str)
        df1['sequence_ratings'] += ',5'   
        df1.drop([c for c in df_holdout.columns if c !='user_id'], axis=1, inplace=True)
        return df1

    def add_random_last_interaction(df):
        all_items = df.sequence_item_ids.map(lambda x: int(x.split(',')[-1])).unique()
        df.sequence_item_ids = \
            df.sequence_item_ids.map(lambda x: x +',' + str(np.random.choice(all_items,1)[0]))

        df.sequence_timestamps = \
            df.sequence_timestamps.map(lambda x: x +',' + str(int(x.split(',')[-1])+30))

        df.sequence_ratings += ',5'  
        return df    

    
    if len(df_train['datetime'].iloc[0]) == len('2011-12-31 19:46:52'):
        format="%Y-%m-%d %H:%M:%S"
    elif len(df_train['datetime'].iloc[0]) == len('2011-12-31'):
        format="%Y-%m-%d"
    else:
        raise "Unknown datetime format"
        
    df_train['datetime'] = pd.to_datetime(df_train['datetime'], format=format)
    df_train['timestamp'] = df_train['datetime'].astype(int)//10**9    
    df_train['rating'] = 5


    # SASRec version
    ratings_group = df_train.sort_values(by=["timestamp"]).groupby("user_id")
    ratings_data_transformed = pd.DataFrame(
        data={
            "user_id": list(ratings_group.groups.keys()),
            "item_ids": list(ratings_group.item_id.apply(list)),
            "ratings": list(ratings_group.rating.apply(list)),
            "timestamps": list(ratings_group.timestamp.apply(list)),
        }
    )



    ratings_data_transformed.item_ids = ratings_data_transformed.item_ids.apply(
                lambda x: ",".join([str(v) for v in x])
            )
    ratings_data_transformed.ratings = ratings_data_transformed.ratings.apply(
        lambda x: ",".join([str(v) for v in x])
    )
    ratings_data_transformed.timestamps = ratings_data_transformed.timestamps.apply(
        lambda x: ",".join([str(v) for v in x])
    )
    ratings_data_transformed.rename(
        columns={
            "item_ids": "sequence_item_ids",
            "ratings": "sequence_ratings",
            "timestamps": "sequence_timestamps",
        },
        inplace=True,
    )
    ratings_data_transformed.reset_index(inplace=True)

    df_holdout['datetime'] = pd.to_datetime(df_holdout['datetime'], format=format)
    df_holdout['timestamp'] = df_holdout['datetime'].astype(int)//10**9   

    df_holdout = df_holdout.sort_values(['user_id','datetime','item_id'])
    df_holdout['time_rank'] = df_holdout.groupby('user_id').datetime.cumcount() + 1

    df_holdout = df_holdout.query('time_rank==1')

    hold_out_filter = ratings_data_transformed.user_id.isin(df_holdout.user_id)
    df1 = add_target_last_interaction(ratings_data_transformed[hold_out_filter], df_holdout)
    df2 = add_random_last_interaction(ratings_data_transformed[~hold_out_filter])

    ratings_data_transformed = pd.concat([df1,df2])
    assert ratings_data_transformed.sequence_timestamps.map(
            lambda x: int(x.split(',')[-1])- int(x.split(',')[-2])).min() >=0    
    
    return ratings_data_transformed





def main(args):
    for dataset_name, split in [('ml-1m','time_split'),
                                ('ml-1m','leave_one_out'),
                                ('ml-20m','time_split'),
                                ('ml-20m','leave_one_out'),
                                ('beeradvocate_r','time_split'),
                                ('kion_r','time_split'),
                                ('s3_beauty','leave_one_out'),
                                ('s3_toys','leave_one_out'),
                                ('s3_sports','leave_one_out'),
                               ]:
        os.makedirs(f'tmp/{dataset_name}', exist_ok=True)
        print('-'*100)
        print(f'dataset_name = {dataset_name}, split = {split}:', end='  ')
        folder = os.path.join(FLAGS.source_folder, f"{dataset_name.replace('-','_')}/{split}/") 
        df_train = pd.read_csv(folder+'train.csv')
        df_holdout = pd.read_csv(folder+'holdout.csv')
        if min(df_train['user_id'].min(),
               df_train['item_id'].min(),
               df_holdout['user_id'].min(),
               df_holdout['item_id'].min(),
              ) > 0:
            print('Adding 1: Not necessary')
        else:

            df_train['user_id'] += 1
            df_train['item_id'] += 1
            df_train.to_csv(folder+'train.csv', index=False)    
            df_holdout['user_id'] += 1
            df_holdout['item_id'] += 1
            df_holdout.to_csv(folder+'holdout.csv', index=False)
            print('Adding 1: Completed.',folder+'holdout.csv')        
        
        os.makedirs(f'tmp/{dataset_name}', exist_ok=True)
        df_train = pd.read_csv(folder+'train.csv')
        df_holdout = pd.read_csv(folder+'holdout.csv')

        df_sasrec_format = from_rectools_to_sasrec_format(df_train, df_holdout)

        file = f'tmp/{dataset_name}/sasrec_format_{split}.csv'
        df_sasrec_format.to_csv(file, index=False)
        print(f'Saved file: {file}')


if __name__ == "__main__":
    app.run(main)