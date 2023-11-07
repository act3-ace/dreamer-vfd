#!/bin/bash -e
NEXT_RELEASE="$1"

# Update Poetry version if lock file exists
if [ -f poetry.lock ]; then
    poetry version "${NEXT_RELEASE}"
    poetry export -f requirements.txt -o requirements.dep.txt --with lint,test,docs,dev,tensor,torch
fi

# Update Version file if it exists
if [ -f VERSION ]; then
    echo "${NEXT_RELEASE}" > VERSION
fi

sed -ri "s,image: reg.git.act3-ace.com/stalwart/dreamer-vfd:.*,image: reg.git.act3-ace.com/stalwart/dreamer-vfd:${NEXT_RELEASE}," k8s/server/deployment.yml
