import json
from pathlib import Path
import numpy as np
import pytest
from fastapi.testclient import TestClient
from sentiment.training import load_data, partition, make_pipeline, train, ROOT
from sentiment.inference import Predictor
from sentiment.web import create_app

@pytest.fixture
def fixture_data(tmp_path):
    path = tmp_path / 'reviews.tsv'
    lines = []
    for i in range(30):
        lines += [f'wonderful movie excellent acting joyful story example{i}\t1', f'boring movie terrible acting awful story example{i}\t0']
    path.write_text('\n'.join(lines),encoding='utf-8')
    return path

@pytest.fixture
def trained(fixture_data,tmp_path):
    output=tmp_path/'model'
    report=train(fixture_data,output)
    return output,report

def test_duplicates_and_conflicts_removed_before_split(fixture_data):
    with fixture_data.open('a') as f:
        f.write('\nWONDERFUL   movie excellent acting joyful story example0\t1\nconflict text\t0\nconflict text\t1')
    rows,audit=load_data(fixture_data)
    assert audit['duplicate_rows_removed']==1
    assert audit['conflicting_rows_removed']==2
    assert len(rows)==60
    a,b=partition(rows)
    assert not ({r['id'] for r in a}&{r['id'] for r in b})
    assert partition(rows)==(a,b)

def test_unicode_line_separator_is_text_not_a_record_boundary(fixture_data):
    with fixture_data.open('a') as f:f.write('\nThe script is\u0085poor\t0')
    rows,_=load_data(fixture_data)
    assert any('poor' in row['text'] for row in rows)

@pytest.mark.parametrize('text',['bad label\t2','missing label','\t1',''])
def test_invalid_data_rejected(tmp_path,text):
    path=tmp_path/'bad.tsv';path.write_text(text)
    with pytest.raises(ValueError):load_data(path)

def test_vectorizer_never_fits_test_vocabulary():
    model=make_pipeline()
    model.fit(['great acting brilliant movie','great story brilliant film','awful acting boring movie','awful story boring film'],[1,1,0,0])
    before=dict(model.named_steps['tfidf'].vocabulary_)
    model.predict(['quarantinedtestword'])
    assert 'quarantinedtestword' not in before
    assert before==model.named_steps['tfidf'].vocabulary_

def test_reproducible_metrics_and_baseline_same_test_rows(trained,fixture_data,tmp_path):
    _,report=trained
    other=train(fixture_data,tmp_path/'repeat')
    assert report['evaluation']==other['evaluation']
    assert report['split']==other['split']
    for key in ['evaluation','baseline']:
        assert sum(map(sum,report[key]['confusion_matrix']))==report['split']['test_count']
        assert 0<=report[key]['f1']<=1

def test_saved_pipeline_prediction_explanation_and_input_validation(trained):
    output,_=trained;a=Predictor(output);b=Predictor(output)
    result=a.predict('wonderful excellent acting')
    assert result==b.predict('wonderful excellent acting')
    assert result['label']=='positive'
    assert a.predict('awful terrible boring')['label']=='negative'
    assert result['positive_score']+result['negative_score']==pytest.approx(1)
    contributions={term['term']:term['contribution'] for term in result['terms']}
    assert contributions['wonderful']>0 and contributions['excellent']>0
    # Neutral words may carry tiny positive/negative weights on different platforms.
    # This short fixture has fewer than eight matched features, so all are reported.
    expected=float(a.model.decision_function(['wonderful excellent acting'])[0])
    assert sum(contributions.values())+a.model.named_steps['classifier'].intercept_[0]==pytest.approx(expected)
    assert a.predict('zzqxxv')['status']=='insufficient_signal'
    for text in ['', '   ', 'x'*5001]:
        with pytest.raises(ValueError):a.predict(text)

def test_corrupt_artifact_fails_closed(trained):
    output,_=trained
    with (output/'pipeline.joblib').open('ab') as f:f.write(b'tamper')
    with pytest.raises(ValueError,match='checksum'):Predictor(output)

def test_api_real_pipeline_and_failure_states(trained,tmp_path):
    output,_=trained;client=TestClient(create_app(output))
    assert client.get('/').status_code==200
    assert client.get('/health').json()['ready'] is True
    assert client.post('/api/analyze',json={'text':'wonderful excellent acting'}).json()['label']=='positive'
    assert client.post('/api/analyze',json={'text':'zzqxxv'}).json()['status']=='insufficient_signal'
    for data in [{'text':'   '},{'text':''},{'text':12},{'text':'a'*5001},{'text':'hello','unknown':True}]:
        assert client.post('/api/analyze',json=data).status_code==422
    assert client.post('/api/analyze',content='{bad',headers={'content-type':'application/json'}).status_code==422
    assert 'train_ids' not in client.get('/api/model').json()['split']
    downloaded=client.get('/api/report')
    assert downloaded.status_code==200
    assert 'attachment' in downloaded.headers['content-disposition']
    assert downloaded.json()['evaluation']==json.loads((output/'report.json').read_text())['evaluation']
    unavailable=TestClient(create_app(tmp_path/'missing'))
    assert unavailable.get('/health').json()['ready'] is False
    assert unavailable.get('/api/model').status_code==503
    assert unavailable.post('/api/analyze',json={'text':'great'}).status_code==503

def test_published_dataset_and_actual_split_audit():
    predictor=Predictor();report=predictor.report
    assert report['dataset']['license']=='CC BY 4.0'
    assert report['dataset']['raw_rows']==1000
    assert set(report['split']['train_ids']).isdisjoint(report['split']['test_ids'])
    rows,audit=load_data(ROOT/'data/imdb_labelled.txt')
    assert audit['unique_rows']==len(rows)
    assert report['split']['train_count']+report['split']['test_count']==len(rows)
